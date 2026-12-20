# Chiaroscuro

A black-and-white photo editor built for monochrome photography.

General-purpose RAW editors treat B&W as a desaturation checkbox. Chiaroscuro
starts from the sensor data instead: RAW files are demosaiced (RCD by default,
with AMaZE, AHD and a CNN available) and denoised into a clean linear RGB
image. A channel mixer and virtual colour filters then decide how colour maps
to grey, followed by tone curves, film presets, local contrast, grain and
masked local adjustments.

It opens RAW files (anything LibRaw reads) and TIFFs, and writes a linear
monochrome DNG or a JPEG. Edits are saved as JSON sidecars next to the source
file.

## Build

Dependencies: CMake, pkg-config, LibRaw, libtiff, exiv2 and libjpeg-turbo.
Optional: SDL3 (the editor window), lensfun (lens correction) and OpenMP.

```
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Prebuilt Linux AppImages and macOS (Apple Silicon) DMGs are attached to
tagged releases.

## Use

```
build/chiaroscuro photo.ORF              # open in the editor
build/chiaroscuro --no-gui --jpeg photo.ORF  # export without the window
build/chiaroscuro --help                 # all options
```

## Test

```
ctest --test-dir build -LE 'slow|gpu'
```

## License

GPL-3.0. See [LICENSE](LICENSE).
