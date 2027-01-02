# Usable in-tree or standalone:
#   cmake -S <src>/examples -B <build> -DCMAKE_PREFIX_PATH=<blis prefix>

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.25...4.4)
    project(blis-examples C)
    find_package(blis REQUIRED)
    set(_blis_lib blis::blis)
    set(_in_tree OFF)
else()
    set(_blis_lib ${BLIS_LINK_TARGET})
    set(_in_tree ON)
endif()

foreach(dir oapi tapi)
    file(GLOB _examples CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/*.c")
    foreach(src ${_examples})
        get_filename_component(name "${src}" NAME_WE)
        set(tgt "example-${dir}-${name}")
        add_executable(${tgt} ${src})
        target_link_libraries(${tgt} PRIVATE ${_blis_lib})
        if(_in_tree)
            blis_in_tree_flags(${tgt})
            # As a subproject, a parent's CMAKE_RUNTIME_OUTPUT_DIRECTORY wins, so the
            # programs sit next to a shared BLIS that lands there (Windows DLL lookup).
            if(PROJECT_IS_TOP_LEVEL OR NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
                set_target_properties(
                    ${tgt}
                    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/examples/${dir}"
                )
            endif()
        elseif(NOT MSVC AND NOT BLIS_IS_MSVC)
            target_link_libraries(${tgt} PRIVATE m)
        endif()
    endforeach()
endforeach()
