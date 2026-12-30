#include <stdarg.h>
#include <string.h>
#include "solar_os_native_abi.h"
#include "solar_os_native_libc_abi.h"
#include "solar_os_native_library_abi.h"
#include "solar_os_native_inference_abi.h"
#include "solar_os_inference_backend_abi.h"
#include "solar_os_native_storage_abi.h"
static const solar_os_native_host_api_v1_t *host;
static const solar_os_native_memory_api_v1_t *memory;
static const solar_os_native_libc_api_v1_t *libc_api;
static const solar_os_native_library_service_api_v1_t *libraries;
static const solar_os_native_inference_api_v1_t *api;
static solar_os_inference_input_t inputs[SOLAR_OS_INFERENCE_PORTS_MAX];
static void print(const char *format,...)
{
    char text[256];va_list args;va_start(args,format);
    int n=libc_api->format(text,sizeof(text),format,args);va_end(args);
    if(n>0)host->write_utf8(text,(size_t)n<sizeof(text)?(size_t)n:sizeof(text)-1);
}
static uint32_t hash(const solar_os_inference_result_t *r)
{
    uint32_t h=2166136261U;
    for(size_t i=0;i<r->count;++i) {
        const unsigned char *p=r->outputs[i].data;
        for(size_t j=0;j<r->outputs[i].tensor.bytes;++j) h=(h^p[j])*16777619U;
    }
    return h;
}
static void clear_inputs(void)
{
    for(size_t i=0;i<SOLAR_OS_INFERENCE_PORTS_MAX;++i)memory->free((void*)inputs[i].data);
    memset(inputs,0,sizeof(inputs));
}
static unsigned cancel_polls;
static bool cancel(void *user)
{ (void)user;return cancel_polls && --cancel_polls==0; }
#define REQUIRE(value) do {int rc=(value);if(rc) {print("VISION_FAILED line=%u rc=%d\n",__LINE__,rc);goto failed;}}while(0)
/* Exercise the downloadable provider on firmware with the native library
 * service, including firmware that has no inference frontend. */
static solar_os_inference_model_info_t direct_info;
static solar_os_inference_result_t direct_output;
static void clear_direct_result(void)
{
    for(size_t i=0;i<SOLAR_OS_INFERENCE_PORTS_MAX;++i) {
        memory->free(direct_output.outputs[i].tensor.exponents);
        memory->free(direct_output.outputs[i].data);
    }
    memset(&direct_output,0,sizeof(direct_output));
}
static int direct(const char *path)
{
    const solar_os_native_storage_api_v1_t *storage=host->get_service(
        SOLAR_OS_NATIVE_STORAGE_SERVICE,1,SOLAR_OS_NATIVE_STORAGE_BASE_SIZE);
    if(!storage)return 1;
    const solar_os_inference_backend_api_v1_t *backend_api=NULL;
    const void *table=NULL;
    uint8_t *source=NULL;
    void *model=NULL;
    uint32_t lease=0,size=0,expected[2]={0};
    REQUIRE(storage->file_size(storage->context,path,&size));
    if(!size || size>SOLAR_OS_INFERENCE_FILE_MAX)goto failed;
    REQUIRE(libraries->acquire("espdl",1,sizeof(*backend_api),&lease,&table));
    backend_api=table;
    source=memory->alloc(size);
    if(!source)goto failed;
    for(uint32_t offset=0;offset<size;) {
        size_t count=size-offset,received=0;
        if(count>SOLAR_OS_NATIVE_STORAGE_READ_MAX)count=SOLAR_OS_NATIVE_STORAGE_READ_MAX;
        REQUIRE(storage->read_file(storage->context,path,offset,source+offset,count,&received));
        if(!received || received>count)goto failed;
        offset+=received;
    }
    REQUIRE(backend_api->load_buffer(source,size,NULL,NULL,&model,&direct_info));
    memory->free(source);source=NULL;
    print("VISION_DIRECT_MODEL bytes=%u inputs=%u outputs=%u\n",
        size,(unsigned)direct_info.input_count,(unsigned)direct_info.output_count);
    if(!direct_info.input_count || direct_info.input_count>SOLAR_OS_INFERENCE_PORTS_MAX)goto failed;
    for(size_t i=0;i<direct_info.input_count;++i) {
        inputs[i]=(solar_os_inference_input_t){direct_info.inputs[i].name,
            memory->alloc(direct_info.inputs[i].bytes),direct_info.inputs[i].bytes,&direct_info.inputs[i]};
        if(!inputs[i].data)goto failed;
    }
    REQUIRE(libraries->unload("espdl")==SOLAR_OS_NATIVE_ERROR_INVALID_STATE ? 0 : 1);
    for(unsigned mode=0;mode<3;++mode) {
        REQUIRE(backend_api->set_mode(model,(solar_os_inference_mode_t)mode));
        for(unsigned seed=0;seed<2;++seed) {
            for(size_t i=0;i<direct_info.input_count;++i) {
                unsigned char *p=(unsigned char*)inputs[i].data;
                for(size_t j=0;j<inputs[i].bytes;++j)p[j]=seed?(j*17+31)%127:0;
            }
            REQUIRE(backend_api->run(model,inputs,direct_info.input_count,NULL,NULL,&direct_output));
            uint32_t value=hash(&direct_output);
            if(!mode)expected[seed]=value;
            if(value!=expected[seed]) {
                print("VISION_MISMATCH expected=%08x actual=%08x\n",expected[seed],value);
                goto failed;
            }
            print("VISION_DIRECT_RUN mode=%u seed=%u hash=%08x inference_us=%llu\n",
                mode,seed,value,direct_output.inference_us);
            clear_direct_result();
        }
    }
    REQUIRE(backend_api->close(model));model=NULL;
    REQUIRE(libraries->release(lease));lease=0;
    REQUIRE(libraries->unload("espdl"));
    print("VISION_DIRECT_OK runs=6 hashes=%08x:%08x\n",expected[0],expected[1]);
    clear_inputs();
    for(size_t i=0;i<SOLAR_OS_INFERENCE_PORTS_MAX;++i) {
        memory->free(direct_info.inputs[i].exponents);
        memory->free(direct_info.outputs[i].exponents);
    }
    return 0;
failed:
    if(model && backend_api)backend_api->close(model);
    clear_inputs();clear_direct_result();
    for(size_t i=0;i<SOLAR_OS_INFERENCE_PORTS_MAX;++i) {
        memory->free(direct_info.inputs[i].exponents);
        memory->free(direct_info.outputs[i].exponents);
    }
    memory->free(source);
    if(lease) {
        libraries->release(lease);
        libraries->unload("espdl");
    }
    return 1;
}
int app_main(int argc,char **argv)
{
    host=solar_os_native_host_v1();
    memory=host->get_service("memory",1,sizeof(*memory));
    libc_api=host->get_service("libc",1,sizeof(*libc_api));
    libraries=host->get_service("library",1,sizeof(*libraries));
    api=host->get_service("inference",1,sizeof(*api));
    if(!memory || !libc_api || !libraries)return 1;
    if(argc==3 && strlen(argv[1])==8 && !memcmp(argv[1],"--direct",8))return direct(argv[2]);
    if(argc!=2 || !api)return 1;
    print("VISION_BEGIN %s\n",argv[1]);
    size_t internal=0,external=0;
    solar_os_inference_t *client=NULL;uint32_t model=0;
    solar_os_inference_result_t *output=NULL;
    const solar_os_inference_model_info_t *info=NULL;
    uint32_t expected[2]={0};
    REQUIRE(api->create(cancel,NULL,&client));
    /* Built-in ModuleCreator caches its registry for the firmware lifetime.
     * Warm that one-time state before checking growth across model cycles. */
    REQUIRE(api->load(client,argv[1],60000,&model));
    REQUIRE(api->unload(client,model));model=0;
    int warm_unload=libraries->unload("espdl");
    if(warm_unload && warm_unload!=SOLAR_OS_NATIVE_ERROR_NOT_FOUND)goto failed;
    internal=memory->free_bytes(false);external=memory->free_bytes(true);
    for(unsigned round=0;round<3;++round) {
        REQUIRE(api->load(client,argv[1],60000,&model));
        REQUIRE(api->info(client,model,&info));
        print("VISION_MODEL round=%u bytes=%u workspace_internal=%u workspace_external=%u resident_internal=%u resident_external=%u\n",
            round,(unsigned)info->model_bytes,(unsigned)info->internal_bytes,(unsigned)info->external_bytes,
            (unsigned)(internal-memory->free_bytes(false)),(unsigned)(external-memory->free_bytes(true)));
        if(info->input_count>SOLAR_OS_INFERENCE_PORTS_MAX)goto failed;
        for(size_t i=0;i<info->input_count;++i) {
            inputs[i]=(solar_os_inference_input_t){info->inputs[i].name,
                memory->alloc(info->inputs[i].bytes),info->inputs[i].bytes,&info->inputs[i]};
            if(!inputs[i].data)goto failed;
        }
        /* The frontend model lease must block native library unload. */
        int unload=libraries->unload("espdl");
        if(unload && unload!=SOLAR_OS_NATIVE_ERROR_NOT_FOUND && unload!=SOLAR_OS_NATIVE_ERROR_INVALID_STATE)goto failed;
        for(unsigned mode=0;mode<3;++mode) {
            REQUIRE(api->set_mode(client,model,(solar_os_inference_mode_t)mode));
            for(unsigned seed=0;seed<2;++seed) {
                for(size_t i=0;i<info->input_count;++i) {
                    unsigned char *p=(unsigned char*)inputs[i].data;
                    for(size_t j=0;j<inputs[i].bytes;++j)p[j]=seed?(j*17+31)%127:0;
                }
                REQUIRE(api->run(client,model,inputs,info->input_count,60000,&output));
                uint32_t value=hash(output);
                if(!round && !mode)expected[seed]=value;
                if(value!=expected[seed]) {print("VISION_MISMATCH expected=%08x actual=%08x\n",expected[seed],value);goto failed;}
                print("VISION_RUN round=%u mode=%u seed=%u hash=%08x inference_us=%llu elapsed_us=%llu resident_internal=%u resident_external=%u\n",
                    round,mode,seed,value,output->inference_us,output->elapsed_us,
                    (unsigned)(internal-memory->free_bytes(false)),(unsigned)(external-memory->free_bytes(true)));
                api->result_free(output);output=NULL;
            }
        }
        cancel_polls=3;
        if(api->run(client,model,inputs,info->input_count,60000,&output)!=SOLAR_OS_NATIVE_ERROR_TIMEOUT)goto failed;
        api->result_free(output);output=NULL;cancel_polls=0;
        REQUIRE(api->run(client,model,inputs,info->input_count,60000,&output));
        uint32_t final_hash=hash(output);
        REQUIRE(api->unload(client,model));model=0;
        unload=libraries->unload("espdl");
        if(unload && unload!=SOLAR_OS_NATIVE_ERROR_NOT_FOUND)goto failed;
        if(hash(output)!=final_hash)goto failed;
        api->result_free(output);output=NULL;clear_inputs();
    }
    api->destroy(client);
    print("VISION_MEMORY internal=%u:%u external=%u:%u\n",(unsigned)internal,
        (unsigned)memory->free_bytes(false),(unsigned)external,(unsigned)memory->free_bytes(true));
    print("VISION_OK rounds=3 runs=21 hashes=%08x:%08x\n",expected[0],expected[1]);return 0;
failed:
    cancel_polls=0;
    if(output)api->result_free(output);
    clear_inputs();if(model)api->unload(client,model);
    if(client)api->destroy(client);
    libraries->unload("espdl");return 1;
}
