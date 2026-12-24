#!/bin/bash

echo "Building docs..."
echo "Ensure you've done a `pip install cherab` first!"
sphinx-build docs/source docs/build "$@"
