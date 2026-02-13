#ifndef RAW_MONO_METADATA_H
#define RAW_MONO_METADATA_H

namespace raw_mono {

// Copy photographic EXIF metadata from a source RAW file to an output DNG.
//
// Copies the Exif SubIFD tags (ISO, exposure, aperture, focal length,
// date/time, lens info, etc.) that darktable needs for noise profiling
// and lens correction.  Does NOT overwrite structural TIFF/DNG tags
// (dimensions, bit depth, photometric, DNG version) already written
// by the DNG writer.  Make, Model, DateTime, Orientation, and Software
// are also skipped because the DNG writer sets them via libtiff.
//
// Must be called AFTER write_dng() has created the output file.
//
// Throws std::runtime_error on failure.
void copy_exif(const char* src_path, const char* dst_path);

// Copy photographic EXIF metadata from a source RAW file to an output JPEG.
//
// Same as copy_exif() but additionally copies Make, Model, DateTime,
// and Orientation (which libjpeg does not set).  Sets Software to
// "raw-mono".
//
// Must be called AFTER write_jpeg() has created the output file.
void copy_exif_jpeg(const char* src_path, const char* dst_path);

} // namespace raw_mono

#endif // RAW_MONO_METADATA_H
