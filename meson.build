project(
    'cherab',
    'cython',
    'c',
    default_options: ['python.install_env=auto'],
    version: files('cherab/core/VERSION'),
    meson_version: '>=1.4',
)

py = import('python').find_installation(pure: false)
numpy = dependency(
    'numpy',
    method: 'config-tool',
    default_options: 'NPY_NO_DEPRECATED_API=NPY_2_0_API_VERSION',
)
cython_dependencies = [numpy]
fs = import('fs')

# Match previous setup.py compile settings.
add_project_arguments('-Wno-unreacheable-code-fallthrough', language: 'c')
cython_args = ['-Wextra', '-Xlegacy_implicit_noexcept=True']
# Temporarily omit legacy_implicit_noexcept to avoid cluttering the build output.
cython_args = ['-Wextra']

# Out-of-tree build means Cython needs to be told to look in
# the source tree for pxd files, at last for namespace packages.
# Seems the dep files aren't used properly for ns packages:
# 'from cherab.core.math cimport ...' looks for cherab/core/math.pxd,
# not cherab/core/math/__init__.pxd.
source_tree = fs.parent(files('meson.build')[0].full_path())
cython_args += [f'-I@source_tree@']

# Support optional annotation, profiling and coverage checking.
annotate = get_option('annotate')
if annotate
    cython_args += ['--annotate']
endif
profiling = get_option('profile')
if profiling
    cython_args += ['-Xprofile=True']
endif
linetrace = get_option('linetrace')
if linetrace
    cython_args += ['-Xlinetrace=True']
    add_project_arguments(
        '-DCYTHON_TRACE=1',
        '-DCYTHON_TRACE_NOGIL=1',
        language: 'c',
    )
endif

subdir('cherab')

# meson-python doesn't work with `install_subdir` because meson prefixes the
# target location with {prefix} rather than {datadir}, and meson-python doesn't
# know how to translate `{prefix}/...` destinations to wheel paths. So we need
# to traverse down the demos tree and use `install_data` for every file instead.
subdir('demos')
