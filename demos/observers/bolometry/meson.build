demo_files = files('admt_tomographic_inversion.py', 'calculate_etendue.py', 'camera_from_mesh_and_coordinates.py', 'camera_from_primitives.py', 'demo_camera_mesh.stl', 'geometry_matrix_with_raytransfer.py', 'geometry_matrix_with_voxels.py', 'inversion_with_raytransfer.py', 'inversion_with_voxels.py', 'irvb.py', 'observe_radiation_function.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
