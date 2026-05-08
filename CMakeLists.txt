cmake_minimum_required(VERSION 3.25)

project(siirlts VERSION 1.0.0 LANGUAGES CXX)

# libpolicyts external lib has all the dependencies we need
find_package(libpolicyts CONFIG REQUIRED)

# Library source
add_subdirectory(src)

