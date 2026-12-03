# MICROLEX v1

All disk sizes use decimal bytes. The first five bytes are ASCII MLEX and version byte 1. The next 32 bytes are the SHA-256 digest of all remaining bytes. The remainder is one zlib stream. Trailer data and checksum mismatches are rejected.

The expanded stream begins with a little-endian uint32 length, then a UTF-8 JSON manifest of that length, then densely concatenated sections in manifest tensor insertion order. There is no padding between tensors. The manifest supplies architecture identifier, width, context, vocabulary in token-ID order and tensor descriptors. Rayling packages also record block and head counts. Architecture identifiers select the GRU or Rayling equations implemented in runtime.py. Word tokenization uses lowercase ASCII word/punctuation splitting followed by longest prefix and ## continuation matching; reserved IDs are pad/user/assistant/end/unknown (0–4).

Each tensor descriptor is [dimensions, precision, rows per scale]. FP32 vectors are little-endian with group zero. A matrix starts with ceil(rows/group) little-endian binary16 scales. The remaining data is signed two's-complement INT8 or packed signed INT4, low nibble first. For an odd scalar count the high nibble of the last byte is padding. Matrix elements are row-major. The zero point is the format constant zero. Multiplication by the applicable scale yields the floating inference weight. Tied embeddings are stored once.

The inspector accounts for exactly 37 container bytes plus compressed stream bytes. It reports expanded manifest and individual tensor byte lengths separately. Shared compression prevents unique attribution of physical compressed bytes to individual tensors. V1 supports dense matrices, FP32 vectors, contiguous row groups and two integer widths.
