demo_files = files('1_ray_transfer_box.py', '2_ray_transfer_cylinder.py', '3_ray_transfer_mask.py', '4_ray_transfer_map.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
