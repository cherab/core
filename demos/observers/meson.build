demo_files = files('groups.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)

subdir('bolometry')
