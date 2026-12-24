# Helper script to generate SRAM initialization files
# Ensures directory exists before writing
# Parameters: OUTPUT_DIR, FILE_NAME (sram0_init.hex or sram1_init.hex), FILE_SIZE (number of hex values)

set(OUTPUT_FILE "${OUTPUT_DIR}/${FILE_NAME}")

# Ensure the output directory exists
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

# Generate word-oriented SRAM0 or byte-oriented SRAM1 zero initializers.
set(ZERO_WORD "00")
if(FILE_NAME STREQUAL "sram0_init.hex")
    set(ZERO_WORD "0000000000000000")
endif()
file(WRITE "${OUTPUT_FILE}" "")
foreach(i RANGE 1 ${FILE_SIZE})
    file(APPEND "${OUTPUT_FILE}" "${ZERO_WORD}\n")
endforeach()

message(STATUS "Generated ${OUTPUT_FILE} with ${FILE_SIZE} entries")
