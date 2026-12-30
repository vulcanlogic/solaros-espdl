// Memory-backed ESP-DL model reader for position-independent native providers.
// The SolarOS adapter validates the FlatBuffer envelope before construction.
#include "fbs_model.hpp"
#include "espdl_generated.h"

#include <algorithm>
#include <climits>
#include <set>
#include <stdexcept>

namespace {
using namespace espdl;

std::string str(const flatbuffers::String *value)
{
    return value ? value->str() : std::string();
}

template<class T, class Map>
const T *lookup(const Map &map, const std::string &name)
{
    auto it = map.find(name);
    return it == map.end() ? nullptr : static_cast<const T *>(it->second);
}

template<class Map, class Vector>
void index_values(Map &map, const Vector *values)
{
    if (values) {
        for (auto *value : *values) {
            if (value) map.emplace(str(value->name()), value);
        }
    }
}

template<class Vector>
std::vector<std::string> names(const Vector *values)
{
    std::vector<std::string> result;
    if (values) {
        for (auto *value : *values) result.push_back(str(value));
    }
    return result;
}

template<class Vector>
std::vector<std::string> value_names(const Vector *values)
{
    std::vector<std::string> result;
    if (values) {
        for (auto *value : *values) result.push_back(str(value->name()));
    }
    return result;
}

template<class Vector>
std::vector<int> integers(const Vector *values)
{
    std::vector<int> result;
    if (values) {
        for (auto value : *values) {
            if (value < INT_MIN || value > INT_MAX) throw std::runtime_error("ESP-DL integer out of range");
            result.push_back(static_cast<int>(value));
        }
    }
    return result;
}

const Attribute *attribute(const Node *node, const std::string &name, AttributeType type)
{
    if (node && node->attribute()) {
        for (auto *item : *node->attribute()) {
            if (item && str(item->name()) == name && item->attr_type() == type) return item;
        }
    }
    return nullptr;
}

const TensorTypeAndShape *tensor_type(const ValueInfo *value)
{
    return value && value->value_info_type() ? value->value_info_type()->value_as_tensor_type() : nullptr;
}

const void *raw(const Tensor *tensor)
{
    return tensor && tensor->raw_data() && tensor->raw_data()->size() ? tensor->raw_data()->Data() : nullptr;
}

dl::dtype_t dtype(TensorDataType type)
{
    // ESP-DL's public dtype_t and schema TensorDataType use ONNX numbering.
    if (type < TensorDataType_FLOAT || type > TensorDataType_UINT64) return dl::DATA_TYPE_UNDEFINED;
    return static_cast<dl::dtype_t>(type);
}

dl::TensorBase *make_tensor(const Tensor *tensor, bool copy, uint32_t caps)
{
    if (!tensor) return nullptr;
    auto shape = integers(tensor->dims());
    auto exponents = integers(tensor->exponents());
    auto type = dtype(tensor->data_type());
    size_t width = dl::dtype_sizeof(type);
    size_t count = 1;
    for (int dim : shape) {
        if (dim <= 0 || count > INT_MAX / static_cast<size_t>(dim))
            throw std::runtime_error("ESP-DL invalid parameter shape");
        count *= dim;
    }
    const void *data = raw(tensor);
    if (!data || !width || count > INT_MAX / width ||
        count * width > tensor->raw_data()->size() * sizeof(AlignedBytes))
        throw std::runtime_error("ESP-DL invalid parameter data");
    if (exponents.empty()) exponents.push_back(0);
    return new dl::TensorBase(shape, data, exponents, type, copy, caps);
}
} // namespace

namespace fbs {
FbsModel::FbsModel(const void *data, size_t size, model_location_type_t location,
                   bool encrypt, bool rodata_move, bool auto_free, bool param_copy)
    : m_param_copy(param_copy), m_location(location), m_encrypt(encrypt),
      m_rodata_move(rodata_move), m_auto_free(auto_free), m_size(size),
      m_data(static_cast<const uint8_t *>(data)), m_model(nullptr)
{
    if (encrypt || !data || size < sizeof(flatbuffers::uoffset_t))
        throw std::runtime_error("ESP-DL requires a validated memory buffer");
    m_model = espdl::GetModel(data);
}

FbsModel::~FbsModel()
{
    if (m_auto_free) heap_caps_free(const_cast<uint8_t *>(m_data));
}

void FbsModel::clear_map()
{
    m_name_to_node_map.clear();
    m_name_to_initial_tensor_map.clear();
    m_name_to_value_info_map.clear();
    m_name_to_test_inputs_value_map.clear();
    m_name_to_test_outputs_value_map.clear();
}

void FbsModel::load_map()
{
    clear_map();
    auto *graph = static_cast<const Model *>(m_model)->graph();
    index_values(m_name_to_node_map, graph->node());
    index_values(m_name_to_initial_tensor_map, graph->initializer());
    index_values(m_name_to_value_info_map, graph->value_info());
    index_values(m_name_to_value_info_map, graph->input());
    index_values(m_name_to_value_info_map, graph->output());
    index_values(m_name_to_test_inputs_value_map, graph->test_inputs_value());
    index_values(m_name_to_test_outputs_value_map, graph->test_outputs_value());
}

std::vector<std::string> FbsModel::topological_sort()
{
    auto *nodes = static_cast<const Model *>(m_model)->graph()->node();
    auto inputs = get_graph_inputs();
    std::set<std::string> available(inputs.begin(), inputs.end());
    for (const auto &entry : m_name_to_initial_tensor_map) available.insert(entry.first);
    std::vector<std::string> result;
    std::set<std::string> done;
    if (!nodes) return result;
    while (result.size() < nodes->size()) {
        size_t previous = result.size();
        for (auto *node : *nodes) {
            auto name = str(node->name());
            if (done.count(name)) continue;
            auto in = names(node->input());
            if (!std::all_of(in.begin(), in.end(), [&](const std::string &n) {
                    return n.empty() || available.count(n);
                })) continue;
            auto out = names(node->output());
            available.insert(out.begin(), out.end());
            result.push_back(name);
            done.insert(name);
        }
        if (result.size() == previous) throw std::runtime_error("ESP-DL invalid graph dependencies");
    }
    return result;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, int &value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_INT);
    if (!a || !a->i() || a->i()->i() < INT_MIN || a->i()->i() > INT_MAX) return ESP_FAIL;
    value = static_cast<int>(a->i()->i());
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, float &value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_FLOAT);
    if (!a || !a->f()) return ESP_FAIL;
    value = a->f()->f();
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, std::string &value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_STRING);
    if (!a || !a->s()) return ESP_FAIL;
    value.assign(reinterpret_cast<const char *>(a->s()->Data()), a->s()->size());
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, std::vector<int> &value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_INTS);
    if (!a || !a->ints()) return ESP_FAIL;
    value = integers(a->ints());
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, std::vector<float> &value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_FLOATS);
    if (!a || !a->floats()) return ESP_FAIL;
    value.assign(a->floats()->begin(), a->floats()->end());
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, dl::quant_type_t &value)
{
    std::string text;
    if (get_operation_attribute(node, name, text) != ESP_OK) return ESP_FAIL;
    if (text == "F32") value = dl::QUANT_TYPE_FLOAT32;
    else if (text == "S8") value = dl::QUANT_TYPE_SYMM_8BIT;
    else if (text == "S16") value = dl::QUANT_TYPE_SYMM_16BIT;
    else if (text == "S32") value = dl::QUANT_TYPE_SYMM_32BIT;
    else if (text == "W8A16" || text == "S8S16") value = dl::QUANT_TYPE_SYMM_W8A16;
    else return ESP_FAIL;
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, dl::activation_type_t &value)
{
    std::string text;
    if (get_operation_attribute(node, name, text) != ESP_OK) return ESP_FAIL;
    if (text == "None" || text == "Linear") value = dl::Linear;
    else if (text == "ReLU" || text == "Relu") value = dl::ReLU;
    else if (text == "LeakyReLU" || text == "LeakyRelu") value = dl::LeakyReLU;
    else if (text == "PReLU" || text == "PRelu") value = dl::PReLU;
    else return ESP_FAIL;
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, dl::resize_mode_t &value)
{
    std::string text;
    if (get_operation_attribute(node, name, text) != ESP_OK) return ESP_FAIL;
    if (text == "nearest") value = dl::RESIZE_NEAREST;
    else if (text == "linear") value = dl::RESIZE_LINEAR;
    else if (text == "cubic") value = dl::RESIZE_CUBIC;
    else return ESP_FAIL;
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_attribute(std::string node, std::string name, dl::TensorBase *&value)
{
    auto *a = attribute(lookup<Node>(m_name_to_node_map, node), name, AttributeType_TENSOR);
    if (!a || !a->t()) return ESP_FAIL;
    value = make_tensor(a->t(), m_param_copy, MALLOC_CAP_DEFAULT);
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_inputs_and_outputs(std::string node, std::vector<std::string> &inputs,
                                                    std::vector<std::string> &outputs)
{
    auto *n = lookup<Node>(m_name_to_node_map, node);
    if (!n) return ESP_FAIL;
    inputs = names(n->input());
    outputs = names(n->output());
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_input_shape(std::string node, int index, std::vector<int> &value)
{
    auto *n = lookup<Node>(m_name_to_node_map, node);
    if (!n || !n->input() || index < 0 || static_cast<unsigned>(index) >= n->input()->size()) return ESP_FAIL;
    auto name = str(n->input()->Get(index));
    value = is_parameter(name) ? get_tensor_shape(name) : get_value_info_shape(name);
    return ESP_OK;
}

esp_err_t FbsModel::get_operation_output_shape(std::string node, int index, std::vector<int> &value)
{
    auto *n = lookup<Node>(m_name_to_node_map, node);
    if (!n || !n->output() || index < 0 || static_cast<unsigned>(index) >= n->output()->size()) return ESP_FAIL;
    value = get_value_info_shape(str(n->output()->Get(index)));
    return ESP_OK;
}

std::string FbsModel::get_operation_type(std::string node)
{
    auto *n = lookup<Node>(m_name_to_node_map, node);
    return n ? str(n->op_type()) : std::string();
}

dl::TensorBase *FbsModel::get_operation_parameter(std::string node, int index, uint32_t caps)
{
    auto *n = lookup<Node>(m_name_to_node_map, node);
    if (!n || !n->input() || index < 0 || static_cast<unsigned>(index) >= n->input()->size()) return nullptr;
    return get_parameter(str(n->input()->Get(index)), caps);
}

dl::TensorBase *FbsModel::get_parameter(std::string name, uint32_t caps)
{
    return make_tensor(lookup<Tensor>(m_name_to_initial_tensor_map, name), m_param_copy, caps);
}

esp_err_t FbsModel::get_operation_lut_name(std::string node, std::string &lut_name, std::string name)
{
    if (get_operation_attribute(node, name, lut_name) != ESP_OK || !is_parameter(lut_name)) return ESP_FAIL;
    return ESP_OK;
}

dl::TensorBase *FbsModel::get_operation_lut(std::string node, uint32_t caps, std::string name)
{
    std::string lut_name;
    return get_operation_lut_name(node, lut_name, name) == ESP_OK ? get_parameter(lut_name, caps) : nullptr;
}

bool FbsModel::is_parameter(std::string name) { return m_name_to_initial_tensor_map.count(name); }
const void *FbsModel::get_tensor_raw_data(std::string name) { return raw(lookup<Tensor>(m_name_to_initial_tensor_map, name)); }
dl::dtype_t FbsModel::get_tensor_dtype(std::string name)
{
    auto *t = lookup<Tensor>(m_name_to_initial_tensor_map, name);
    return t ? dtype(t->data_type()) : dl::DATA_TYPE_UNDEFINED;
}
std::vector<int> FbsModel::get_tensor_shape(std::string name)
{
    auto *t = lookup<Tensor>(m_name_to_initial_tensor_map, name);
    return t ? integers(t->dims()) : std::vector<int>();
}
std::vector<int> FbsModel::get_tensor_exponents(std::string name)
{
    auto *t = lookup<Tensor>(m_name_to_initial_tensor_map, name);
    return t ? integers(t->exponents()) : std::vector<int>();
}

dl::dtype_t FbsModel::get_value_info_dtype(std::string name)
{
    auto *t = tensor_type(lookup<ValueInfo>(m_name_to_value_info_map, name));
    return t ? dtype(t->elem_type()) : dl::DATA_TYPE_UNDEFINED;
}
std::vector<int> FbsModel::get_value_info_shape(std::string name)
{
    auto *t = tensor_type(lookup<ValueInfo>(m_name_to_value_info_map, name));
    std::vector<int> result;
    if (!t || !t->shape() || !t->shape()->dim()) return result;
    for (auto *d : *t->shape()->dim()) {
        auto *v = d->value();
        if (!v || v->dim_type() != DimensionValueType_VALUE || v->dim_value() < 0 || v->dim_value() > INT_MAX)
            throw std::runtime_error("ESP-DL invalid tensor dimension");
        result.push_back(static_cast<int>(v->dim_value()));
    }
    return result;
}
int FbsModel::get_value_info_exponent(std::string name)
{
    auto *v = lookup<ValueInfo>(m_name_to_value_info_map, name);
    auto exponents = v ? integers(v->exponents()) : std::vector<int>();
    return exponents.empty() ? 0 : exponents.front();
}

const void *FbsModel::get_test_input_tensor_raw_data(std::string name) { return raw(lookup<Tensor>(m_name_to_test_inputs_value_map, name)); }
const void *FbsModel::get_test_output_tensor_raw_data(std::string name) { return raw(lookup<Tensor>(m_name_to_test_outputs_value_map, name)); }
dl::TensorBase *FbsModel::get_test_input_tensor(std::string name)
{
    return make_tensor(lookup<Tensor>(m_name_to_test_inputs_value_map, name), true, MALLOC_CAP_DEFAULT);
}
dl::TensorBase *FbsModel::get_test_output_tensor(std::string name)
{
    return make_tensor(lookup<Tensor>(m_name_to_test_outputs_value_map, name), true, MALLOC_CAP_DEFAULT);
}
std::vector<std::string> FbsModel::get_test_outputs_name() { return value_names(static_cast<const Model *>(m_model)->graph()->test_outputs_value()); }
std::vector<std::string> FbsModel::get_graph_inputs() { return value_names(static_cast<const Model *>(m_model)->graph()->input()); }
std::vector<std::string> FbsModel::get_graph_outputs() { return value_names(static_cast<const Model *>(m_model)->graph()->output()); }
std::string FbsModel::get_model_name() { return str(static_cast<const Model *>(m_model)->graph()->name()); }
int64_t FbsModel::get_model_version() { return static_cast<const Model *>(m_model)->model_version(); }
std::string FbsModel::get_model_doc_string() { return str(static_cast<const Model *>(m_model)->doc_string()); }
std::string FbsModel::get_model_metadata_prop(const std::string &key)
{
    auto *properties = static_cast<const Model *>(m_model)->metadata_props();
    if (properties) {
        for (auto *p : *properties) {
            if (str(p->key()) == key) return str(p->value());
        }
    }
    return {};
}
void FbsModel::get_model_size(size_t *internal, size_t *psram, size_t *psram_rodata, size_t *flash)
{
    if (internal) *internal = 0;
    if (psram) *psram = m_size;
    if (psram_rodata) *psram_rodata = 0;
    if (flash) *flash = 0;
}
void FbsModel::print() { ESP_LOGI("ESP-DL", "%s", get_model_name().c_str()); }
} // namespace fbs
