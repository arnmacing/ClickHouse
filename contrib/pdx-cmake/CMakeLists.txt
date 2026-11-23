set(PDX_PROJECT_DIR "${ClickHouse_SOURCE_DIR}/contrib/pdx")

# cwida/PDX: header-only IVF index in the PDX layout with PDXearch pruning (ADSampling).
add_library(_pdx INTERFACE)
target_include_directories(_pdx SYSTEM INTERFACE "${PDX_PROJECT_DIR}/include")
target_link_libraries(_pdx INTERFACE _superkmeans)

add_library(ch_contrib::pdx ALIAS _pdx)
