#pragma once

// Minimal fallback header used only when system libjsoncpp-dev is not installed.
// Upstream rwkv_adapter.hpp includes <json/json.h> for Package::manifest and list().
namespace Json {
struct Value {};
} // namespace Json
