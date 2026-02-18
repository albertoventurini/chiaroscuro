#!/bin/sh

set -e

cmake --build /home/alberto/Devel/raw_monochrome/build -j$(nproc)
