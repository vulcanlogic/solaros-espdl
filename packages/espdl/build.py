#!/usr/bin/env python3
"""Build the standalone ESP-DL provider with a private target SDK build.

The SDK uses the normal SolarOS dependency overlays and a generated private
flavor. Imports are limited to the library host and standard C helpers.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path(os.environ.get('SOLAROS_FIRMWARE_PROJECT_DIR', REPO.parent / 'solar_os')).resolve()
DEFAULT_ENVIRONMENTS = {
    'esp32s3': 'freenove_esp32_s3_display_4_0',
    'esp32p4': 'waveshare_esp32_p4_wifi6',
    'esp32s31': 'seeed_epaper_101',
}


def prepare_sdk(environment):
    """Configure separately from firmware builds and build only SDK archives."""
    sdk_root = ROOT / '.pio/espdl-sdk'
    sdk_root.mkdir(parents=True, exist_ok=True)
    flavor, count = re.subn(r'^inference_backend = false$', 'inference_backend = true',
                           (ROOT / 'flavors/full.toml').read_text(), flags=re.M)
    if count != 1:
        raise ValueError('Expected full flavor to select downloadable inference')
    flavor_file = sdk_root / 'full.toml'
    if not flavor_file.exists() or flavor_file.read_text() != flavor:
        flavor_file.write_text(flavor)
    build_root = sdk_root / 'build'
    cached = build_root / environment
    # Do not inherit the caller's firmware flavor, board, or build directory.
    build_env = {key: value for key, value in os.environ.items()
                 if not key.startswith('SOLAR_OS_')}
    build_env.update(PLATFORMIO_BUILD_DIR=str(build_root), SOLAR_OS_FLAVOR='full',
                     SOLAR_OS_FLAVOR_FILE=str(flavor_file), SOLAR_OS_LAYOUT='ota',
                     SOLAROS_ESPDL_DIR=str(REPO))
    core = Path(os.environ.get('PLATFORMIO_CORE_DIR', Path.home() / '.platformio'))
    pio = os.environ.get('SOLAROS_PIO') or str(core / 'penv/bin/pio')
    if not Path(pio).is_file():
        pio = shutil.which(pio) or shutil.which('pio')
    if not pio:
        raise ValueError('PlatformIO not found; set SOLAROS_PIO')
    print(f'ESP-DL: configuring SDK for {environment} in {cached}', flush=True)
    # envdump runs framework configuration without compiling firmware or writing
    # a second compilation database into the checkout root.
    log = sdk_root / 'configure.log'
    with log.open('w') as stream:
        result = subprocess.run([pio, 'run', '--project-dir', str(ROOT), '-e', environment,
                                 '-t', 'envdump'], env=build_env, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f'SDK configuration failed; see {log}\n{log.read_text()}')
    # Configuration itself takes the same lock in the PlatformIO subprocess.
    # Hold it for archive compilation and all subsequent provider compilation.
    sys.path.insert(0, str(ROOT / 'scripts'))
    from solaros_build_lock import acquire_project_build_lock
    acquire_project_build_lock(ROOT, environment)
    cache = (cached / 'CMakeCache.txt').read_text()
    match = re.search(r'^CMAKE_COMMAND:INTERNAL=(.+)$', cache, re.M)
    if match is None:
        raise ValueError(f'CMake executable missing from {cached / "CMakeCache.txt"}')
    cmake = match.group(1)
    # Ninja can rerun configuration after the overlay updates dependencies.
    # Use the exact ESP-IDF selected by PlatformIO for that configuration.
    project = json.loads((cached / 'project_description.json').read_text())
    build_env['IDF_PATH'] = project['idf_path']
    rom_elfs = core / 'packages/tool-esp-rom-elfs'
    if rom_elfs.is_dir():
        build_env.setdefault('ESP_ROM_ELF_DIR', str(rom_elfs) + '/')
    print('ESP-DL: building SDK archives', flush=True)
    subprocess.run([cmake, '--build', str(cached), '--target',
                    '__idf_espressif__esp-dl', '__idf_espdl_schema'],
                   env=build_env, check=True)
    return cached


def load_sdk_commands(cached):
    required = ('compile_commands.json',
                'esp-idf/espressif__esp-dl/libespressif__esp-dl.a',
                'esp-idf/espdl_schema/libespdl_schema.a')
    missing = [name for name in required if not (cached / name).is_file()]
    if missing:
        raise ValueError(f'Incomplete ESP-DL SDK build at {cached}: missing {", ".join(missing)}. '
                         'Omit --sdk-build-dir to prepare the SDK automatically.')
    commands = json.loads((cached / 'compile_commands.json').read_text())
    adapter = next((c for name in ('solar_os_inference_espdl.cpp', 'dl_model_base.cpp')
                    for c in commands if c['file'].endswith(name)), None)
    if adapter is None:
        raise ValueError(f'No ESP-DL compile commands in {cached}; enable inference_backend '
                         'or omit --sdk-build-dir to prepare the SDK automatically.')
    return commands, adapter


def build(environment, output, sdk_build_dir=None, expected_target=None):
    sys.path.insert(0, str(ROOT / 'scripts'))
    runtime = ROOT / 'scripts/native_module'
    if not runtime.is_dir():
        runtime = ROOT / 'modules/espdl'
    sys.path.insert(0, str(runtime))
    from fix_frames import fix
    from verify import verify, remove_noop_relocations
    from build_sdk import check_private_cxx_runtime
    from pack_native_sdk import pack_elf
    output.mkdir(parents=True, exist_ok=True)
    if sdk_build_dir is None:
        cached = prepare_sdk(environment)
    else:
        from solaros_build_lock import acquire_project_build_lock
        acquire_project_build_lock(ROOT, environment)
        cached = sdk_build_dir
    commands, adapter = load_sdk_commands(cached)
    compiler = shlex.split(adapter['command'])[0]
    prefix = compiler[:-3]  # g++
    target_match = re.search(r'^IDF_TARGET:STRING=(.+)$', (cached/'CMakeCache.txt').read_text(), re.M)
    if not target_match:
        raise ValueError(f'SDK target missing from {cached / "CMakeCache.txt"}')
    target = target_match.group(1)
    if target not in ('esp32s3', 'esp32p4', 'esp32s31'):
        raise ValueError(f'Unsupported ESP-DL target: {target}')
    if expected_target and target != expected_target:
        raise ValueError(f'SDK target {target} differs from requested target {expected_target}')
    riscv = target != 'esp32s3'
    machine = 243 if riscv else 94
    if riscv:
        from build_native_component import riscv_target_flags
        from build_riscv_module_runtime import runtime_directory
        arch = riscv_target_flags(target)
        pic_runtime = runtime_directory(prefix+'gcc', cxx=True)
        layout = runtime/'riscv_layout.ld'
        link_flags = ['-Wl,--gc-sections,-z,max-page-size=4096,--no-relax']
    else:
        check_private_cxx_runtime(compiler)
        arch = ['-mlongcalls']
        layout = runtime/'layout.ld'
        link_flags = []
    pic_flags = ['-fPIC', '-fvisibility=hidden'] + (['-mno-relax', '-g0'] if riscv else [])

    def run(tool, *arguments, **kwargs):
        return subprocess.run([prefix + tool, *map(str, arguments)], check=True, **kwargs)

    def compile_cpp(source, target, template=None, extra=()):
        entry = next(c for c in commands if c['file'].endswith(template)) if template else adapter
        args = shlex.split(entry['command'])
        args[args.index('-o') + 1] = str(output / target)
        args[-1] = str(source)
        args += [*pic_flags, '-DSOLAR_OS_INFERENCE_EXTERNAL=1',
                 '-I'+str(ROOT/'include'), '-I'+str(ROOT/'src/services'),
                 '-I'+str(ROOT/'src'), '-I'+str(cached/'generated/solar_os'),
                 '-I'+str(REPO/'schema/include'), '-I'+str(REPO/'src'), *extra]
        subprocess.run(args, cwd=entry['directory'], check=True)
        return output / target

    def compile_c(source, target, template=adapter):
        args = shlex.split(template['command'])
        args[0] = prefix + 'gcc'
        args = [a for a in args if not a.startswith('-std=') and a not in ('-fexceptions','-fno-rtti','-fuse-cxa-atexit') and not a.endswith('/toolchain/cxxflags')]
        args[args.index('-o') + 1] = str(output / target)
        args[-1] = str(source)
        args += ['-std=gnu11', *arch, *pic_flags,
                 '-I'+str(ROOT/'include'), '-I'+str(ROOT/'src/services'), '-I'+str(ROOT/'src'),
                 '-I'+str(ROOT/'scripts')]
        subprocess.run(args, cwd=template['directory'], check=True)
        return output / target

    def private_archive(source, name):
        target = output / name
        run('objcopy', '--set-section-flags', '.rodata*=alloc,load,data,contents',
            '--set-section-flags', '.gcc_except_table*=alloc,load,data,contents',
            '--set-section-flags', '.eh_frame*=alloc,load,data,contents', source, target)
        return target

    if riscv:
        # IDF builds static firmware objects. Recompile the same target sources
        # and SIMD assembly with position-independent addressing for the ELF.
        engine = output/'engine.a'
        schema = output/'schema.a'
        staging = output/'pic'
        staging.mkdir(exist_ok=True)

        def pic_entry(entry):
            args = shlex.split(entry['command'])
            index = args.index('-o') + 1
            obj = staging / args[index]
            obj.parent.mkdir(parents=True, exist_ok=True)
            args[index] = str(obj)
            subprocess.run(args + pic_flags, cwd=entry['directory'], check=True)
            return obj

        for library, component in ((engine, '__idf_espressif__esp-dl.dir/'), (schema, '__idf_espdl_schema.dir/')):
            entries = [c for c in commands if component in c['command']]
            if not entries:
                raise ValueError(f'Missing SDK compile commands for {component}')
            print(f'ESP-DL: compiling {len(entries)} PIC objects for {target}', flush=True)
            with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 1)) as pool:
                objects = list(pool.map(pic_entry, entries))
            library.unlink(missing_ok=True)
            run('ar', 'rcs', library, *objects)
        archives = [engine, schema]
        archives += [pic_runtime/name for name in ('libstdc++.a', 'libunwind_pic.a', 'libm.a', 'libc.a', 'libsoftfp.a')]
    else:
        engine = private_archive(cached/'esp-idf/espressif__esp-dl/libespressif__esp-dl.a', 'engine.a')
        fbs = private_archive(ROOT/'managed_components/espressif__esp-dl/fbs_loader/lib/esp32s3/libfbs_model.a', 'fbs.a')
        schema = private_archive(cached/'esp-idf/espdl_schema/libespdl_schema.a', 'schema.a')
        archives = [engine, fbs, schema]
        for name in ('libstdc++.a', 'libgcc.a'):
            source = subprocess.check_output([compiler, '-print-file-name='+name], text=True).strip()
            archives.append(private_archive(source, name))

    members = subprocess.check_output([prefix+'ar','t',str(engine)],text=True).splitlines()
    def member(source):
        matches=[name for name in members if name in (source+'.o',source+'.obj')]
        if len(matches)!=1:raise ValueError('Expected one archive member for '+source)
        return matches[0]
    base_source = ROOT/'managed_components/espressif__esp-dl/dl/module/src/dl_module_base.cpp'
    text = base_source.read_text()
    marker = '#include "solar_os_dl_workers.inc"'
    if text.count(marker) != 1:
        raise ValueError('ESP-DL worker overlay changed; review the prototype')
    (output/'base.cpp').write_text(text.replace(marker, (HERE/'workers.inc').read_text()))
    base = compile_cpp(output/'base.cpp', member('dl_module_base.cpp'), 'dl_module_base.cpp')
    run('ar', 'r', engine, base)
    # Replaced objects carry fresh read-only sections too.
    if not riscv:
        run('objcopy', '--set-section-flags', '.rodata*=alloc,load,data,contents',
            '--set-section-flags', '.gcc_except_table*=alloc,load,data,contents',
            '--set-section-flags', '.eh_frame*=alloc,load,data,contents', engine)
    port = HERE/'port.c' if runtime.parent == ROOT/'scripts' else runtime/'port.c'
    objects = [compile_cpp(REPO/'src/solar_os_inference_espdl.cpp', 'adapter.o'),
               compile_cpp(HERE/'library.cpp', 'library.o'),
               compile_cpp(REPO/'src/solar_os_inference_espdl_api.cpp', 'api.o'),
               compile_c(port, 'port.o'), compile_c(HERE/'dtype.c', 'dtype.o')]
    if riscv:
        objects.append(compile_cpp(HERE/'fbs_model_pic.cpp', 'fbs_model.o'))
        run('gcc', *arch, '-Os', *pic_flags, '-fno-builtin', '-ffunction-sections',
            '-fdata-sections', '-c', ROOT/'scripts/native_riscv_runtime.c', '-o', output/'riscv_runtime.o')
        objects.append(output/'riscv_runtime.o')
    for name in (('weak',) if riscv else ('anchor', 'weak')):
        run('gcc', *arch, '-c', runtime/(name+'.S'), '-o', output/(name+'.o'))
        objects.append(output/(name+'.o'))
    # BFD 2.43.1 aborts on final shared --gc-sections with C++ exception data.
    # Bind private definitions before the shared link; retain archive contents.
    run('g++', *arch, '-r', '-nostdlib', *objects, '-Wl,--start-group', *archives,
        *(['-lgcc'] if riscv else []), '-Wl,--end-group', '-o', output/'bundle.o')
    # Upstream's max-pool assembly has an orphan .type declaration, with no
    # definition or relocation. objcopy refuses stripping a referenced symbol.
    pool_symbol = {'esp32s3': 'dl_tie728_s8_max_pool2d',
                   'esp32p4': 'dl_esp32p4_s8_max_pool2d',
                   'esp32s31': 'dl_esp32p4_s8_max_pool2d'}.get(target)
    if pool_symbol:
        run('objcopy', '--strip-symbol='+pool_symbol, output/'bundle.o')
    run('objcopy', '--keep-global-symbol=app_main', output/'bundle.o', output/'local.o')
    run('g++', *arch, '-nostartfiles', '-nostdlib', '-shared', '-Wl,-Bsymbolic', *link_flags,
        '-Wl,-T,'+str(layout), '-Wl,-e,app_main', output/'local.o',
        '-o', output/'espdl.debug.elf')
    artifact = output/'espdl.library.elf'
    shutil.copyfile(output/'espdl.debug.elf', artifact)
    remove_noop_relocations(artifact)
    if not riscv:
        fix(artifact)
    expected = {'solar_os_native_library_host_v1','memcpy','memmove','memset','memcmp','strlen'}
    imports=verify(artifact,expected,machine=machine)
    if riscv:
        run('strip', '--strip-unneeded', '--remove-section=.riscv.attributes', artifact)
    else:
        run('strip', '--strip-unneeded', '--remove-section=.got.loc', '--remove-section=.dynamic',
            '--remove-section=.xt.lit', '--remove-section=.xt.prop', '--remove-section=.xtensa.info', artifact)
    artifact.write_bytes(pack_elf(artifact.read_bytes(), HERE / 'module.toml', ROOT / 'include'))
    verify(artifact, expected, machine=machine)
    report = {'environment':environment,'target':target,'artifact_bytes':artifact.stat().st_size,
              'imports':imports,
              'profile':'Full SDK operator registry, single/auto/dual, in-memory EDL1/EDL2'}
    fixtures=[]
    for short,name in [('int8','arithmetic_int8'),('float32','arithmetic_float32'),
                       ('simd','arithmetic_simd_int8'),('oversized','arithmetic_oversized')]:
        data=(ROOT/'tests/fixtures/inference'/(name+'.espdl')).read_bytes()
        fixtures.append('static const unsigned char fixture_'+short+'[]={'+','.join(map(str,data))+'};')
    (output/'fixtures.h').write_text('\n'.join(fixtures)+'\n')
    run('gcc',*arch,'-Os',*pic_flags,'-I'+str(ROOT/'include'),
        '-I'+str(output),'-c',HERE/'probe.c','-o',output/'probe.o')
    probe_runtime = [output/'riscv_runtime.o', pic_runtime/'libsoftfp.a'] if riscv else [output/'anchor.o', output/'libgcc.a']
    run('g++',*arch,'-r','-nostdlib',output/'probe.o',
        '-Wl,--start-group',*probe_runtime,'-Wl,--end-group','-o',output/'probe-bundle.o')
    run('objcopy','--keep-global-symbol=app_main',output/'probe-bundle.o',output/'probe-local.o')
    run('g++',*arch,'-nostartfiles','-nostdlib','-shared','-Wl,-Bsymbolic',*link_flags,
        '-Wl,-T,'+str(layout),'-Wl,-e,app_main',output/'probe-local.o',
        '-o',output/'espdl-check.app.elf')
    if riscv:
        run('strip', '--strip-unneeded', '--remove-section=.riscv.attributes', output/'espdl-check.app.elf')
    remove_noop_relocations(output/'espdl-check.app.elf')
    verify(output/'espdl-check.app.elf',{'solar_os_native_host_v1','memcpy','memset','memcmp','strlen'},machine=machine)
    report['sha256']={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                      for name in ('espdl.library.elf','espdl-check.app.elf')}
    run('gcc',*arch,'-Os',*pic_flags,'-I'+str(ROOT/'include'),
        '-c',HERE/'vision_check.c','-o',output/'vision.o')
    run('g++',*arch,'-r','-nostdlib',output/'vision.o',
        '-Wl,--start-group',*probe_runtime,'-Wl,--end-group','-o',output/'vision-bundle.o')
    run('objcopy','--keep-global-symbol=app_main',output/'vision-bundle.o',output/'vision-local.o')
    run('g++',*arch,'-nostartfiles','-nostdlib','-shared','-Wl,-Bsymbolic',*link_flags,
        '-Wl,-T,'+str(layout),'-Wl,-e,app_main',output/'vision-local.o',
        '-o',output/'espdl-vision-check.app.elf')
    if riscv:
        run('strip', '--strip-unneeded', '--remove-section=.riscv.attributes', output/'espdl-vision-check.app.elf')
    remove_noop_relocations(output/'espdl-vision-check.app.elf')
    verify(output/'espdl-vision-check.app.elf',{'solar_os_native_host_v1','memcpy','memset','memcmp','strlen'},machine=machine)
    report['sha256']['espdl-vision-check.app.elf']=hashlib.sha256((output/'espdl-vision-check.app.elf').read_bytes()).hexdigest()
    (output/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return prefix


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', help='Override the target SDK environment')
    parser.add_argument('--target', choices=DEFAULT_ENVIRONMENTS)
    parser.add_argument('--firmware-project', type=Path, default=ROOT)
    parser.add_argument('--sdk-build-dir', type=Path,
                        help='Reuse a completed SDK build with inference_backend enabled')
    parser.add_argument('--output', type=Path, default=REPO/'.pio/modules/espdl')
    args = parser.parse_args()
    ROOT = args.firmware_project.resolve()
    try:
        build(args.environment or DEFAULT_ENVIRONMENTS[args.target or 'esp32s3'], args.output.resolve(),
              args.sdk_build_dir.resolve() if args.sdk_build_dir else None, args.target)
    except (OSError, ValueError) as error:
        raise SystemExit(f'ESP-DL build failed: {error}') from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f'ESP-DL build failed: {Path(error.cmd[0]).name} exited {error.returncode}') from None
