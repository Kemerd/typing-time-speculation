# Command line front end for the library.
add_executable(tidewatch_cli tidewatch_cli.cpp)
set_target_properties(tidewatch_cli PROPERTIES OUTPUT_NAME tidewatch)
target_link_libraries(tidewatch_cli PRIVATE tidewatch::tidewatch tidewatch_warnings)

install(TARGETS tidewatch_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
