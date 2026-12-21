py_files = files()
pxd_files = files()
pyx_files = files()
data_files = files('BottomBaffle.obj', 'BottomDivertorFloor.obj', 'BottomInnerVerticalTarget.obj', 'BottomOuterVerticalTarget.obj', 'InnerDivertorBaffle.obj', 'InnerWallLimiter.obj', 'OuterWallLimiter.obj', 'TopBaffle.obj', 'TopDivertorFloor.obj', 'TopInnerVerticalTarget.obj', 'TopOuterVerticalTarget.obj')

# Preserve source hierarchy in installed location.
install_subdir = fs.parent(files('meson.build'))

foreach pyx_file : pyx_files
    py.extension_module(
        fs.stem(pyx_file),
        pyx_file,
        dependencies: cython_dependencies,
        install: true,
        subdir: install_subdir,
        cython_args: cython_args,
    )
endforeach

py.install_sources(
    py_files + pxd_files + data_files,
    subdir: install_subdir,
)
