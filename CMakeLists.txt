cmake_minimum_required(VERSION 3.16)

project(Desk_App VERSION 0.1 LANGUAGES CXX)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)

set(PROJECT_SOURCES
        main.cpp
        mainwindow.cpp
        mainwindow.h
        mainwindow.ui
        ImageView.cpp
        ImageView.h
        YoloOnnxDetector.cpp
        YoloOnnxDetector.h
        LossCurveWidget.cpp
        LossCurveWidget.h
)

if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
    qt_add_executable(Desk_App
        MANUAL_FINALIZATION
        ${PROJECT_SOURCES}
    )
# Define target properties for Android with Qt 6 as:
#    set_property(TARGET Desk_App APPEND PROPERTY QT_ANDROID_PACKAGE_SOURCE_DIR
#                 ${CMAKE_CURRENT_SOURCE_DIR}/android)
# For more information, see https://doc.qt.io/qt-6/qt-add-executable.html#target-creation
else()
    if(ANDROID)
        add_library(Desk_App SHARED
            ${PROJECT_SOURCES}
        )
# Define properties for Android with Qt 5 after find_package() calls as:
#    set(ANDROID_PACKAGE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/android")
    else()
        add_executable(Desk_App
            ${PROJECT_SOURCES}
        )
    endif()
endif()

target_link_libraries(Desk_App PRIVATE Qt${QT_VERSION_MAJOR}::Widgets)

set(ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime root directory, e.g. D:/onnxruntime-win-x64")
if(ONNXRUNTIME_DIR)
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS
            "${ONNXRUNTIME_DIR}/include"
            "${ONNXRUNTIME_DIR}/include/onnxruntime/core/session"
    )

    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        HINTS
            "${ONNXRUNTIME_DIR}/lib"
            "${ONNXRUNTIME_DIR}/lib/x64"
            "${ONNXRUNTIME_DIR}/build/Windows/Release/Release"
    )

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        target_include_directories(Desk_App PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
        target_link_libraries(Desk_App PRIVATE ${ONNXRUNTIME_LIBRARY})
        target_compile_definitions(Desk_App PRIVATE USE_ONNXRUNTIME)
        message(STATUS "ONNX Runtime enabled: ${ONNXRUNTIME_LIBRARY}")
    else()
        message(WARNING "ONNXRUNTIME_DIR is set, but headers or library were not found. C++ ONNX inference will be disabled.")
    endif()
else()
    message(WARNING "ONNXRUNTIME_DIR is not set. C++ ONNX inference page will be built, but runtime inference will be disabled.")
endif()

# Qt for iOS sets MACOSX_BUNDLE_GUI_IDENTIFIER automatically since Qt 6.1.
# If you are developing for iOS or macOS you should consider setting an
# explicit, fixed bundle identifier manually though.
if(${QT_VERSION} VERSION_LESS 6.1.0)
  set(BUNDLE_ID_OPTION MACOSX_BUNDLE_GUI_IDENTIFIER com.example.Desk_App)
endif()
set_target_properties(Desk_App PROPERTIES
    ${BUNDLE_ID_OPTION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    MACOSX_BUNDLE TRUE
    WIN32_EXECUTABLE TRUE
)

include(GNUInstallDirs)
install(TARGETS Desk_App
    BUNDLE DESTINATION .
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(Desk_App)
endif()
