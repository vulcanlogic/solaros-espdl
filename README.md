# ESP-DL inference for SolarOS

The `espdl` library provides the ESP-DL 3.3.13 resident-model inference engine
for ESP32-S3, ESP32-P4 and ESP32-S31 devices with PSRAM. Install it with `pkg install espdl` on
compatible firmware. See the [provider manual](packages/espdl/README.md) for
model loading, SDK headers and numerical/vision probes.

## Build

Place this repository beside the matching `solar_os` checkout. It uses the
firmware's public inference and native-library ABIs, managed ESP-DL dependency,
SDK configuration and shared native-module linker tools.

```sh
cmake -S packages/espdl -B build/espdl
cmake --build build/espdl --target typed_elf
# Select IDF_TARGET=esp32p4 or esp32s31 for a RISC-V build.
```

Use `-DSOLAROS_FIRMWARE_PROJECT_DIR=/path/to/solar_os` when the firmware lives
elsewhere. You can also build the library and probes directly:

```sh
python3 packages/espdl/build.py --firmware-project ../solar_os
```

The Python build creates a private SDK in the firmware build cache, enables
its optional `inference_backend` group and builds the pinned SDK archives.
Outputs are stored in `.pio/modules/espdl` in this checkout unless `--output`
is supplied. See the provider manual for `--environment` and `--sdk-build-dir`.
Custom firmware can enable `inference_backend = true` with this repository
present; set `SOLAROS_ESPDL_DIR` to its absolute path for another checkout layout.
The full built-in P4 image needs a larger app partition than the standard
7 MiB OTA slot, or a smaller custom flavor.

CID discovers the package from `packages/`. Select `--module espdl` in CID or
pass `--module-root ../solaros-espdl/packages`.

## Tests

```sh
python3 -m unittest discover -s tests
```

The host suite uses the corresponding firmware's original arithmetic model
fixtures and host SDK stubs. The provider also includes numerical and vision
ELF probes and device test scripts in `tests/hil`. They require an explicitly
selected compatible device and models.

## Source and licenses

Extracted from SolarOS `8390dee4`; the underlying provider uses ESP-DL 3.3.13.
SolarOS code retains its [Apache 2.0 notice](LICENSE.md). The [model schema
provenance](schema/README.solaros.md) records the ESP-DL and FlatBuffers source
versions and license notices. The RISC-V native builds use position-independent
SDK operators, the public ESP-DL schema and a private model reader.
