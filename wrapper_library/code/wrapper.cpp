// wrapper.cpp
// ONNX Runtime Wrapper for LabVIEW (Linux/Windows) под ONNX Runtime 1.24+

#include <onnxruntime_cxx_api.h>
#include "wrapper.h"

#include <iostream>
#include <vector>
#include <map>
#include <mutex>
#include <cstring>
#include <cstdio>
#include <cstdint>

#ifdef _WIN32
    #define EXPORT_FUNCTION __declspec(dllexport)
    #define PLATFORM_STRDUP _strdup
    #define PLATFORM_SNPRINTF _snprintf
    #include <windows.h>
    
    static std::wstring Utf8ToWide(const char* utf8) {
        if (!utf8) return std::wstring();
        int len = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, nullptr, 0);
        if (len <= 0) return std::wstring();
        std::wstring wide(len, 0);
        MultiByteToWideChar(CP_UTF8, 0, utf8, -1, &wide[0], len);
        wide.resize(len - 1);
        return wide;
    }
#else
    #define EXPORT_FUNCTION __attribute__((visibility("default")))
    #define PLATFORM_STRDUP strdup
    #define PLATFORM_SNPRINTF snprintf
#endif

// ============================================================================
// Глобальные переменные
// ============================================================================
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LabVIEW_ONNX_Multi");
Ort::AllocatorWithDefaultOptions allocator;
std::mutex sessionMutex;

typedef std::lock_guard<std::mutex> MutexLock;

// Вспомогательные макросы для обхода угловых скобок шаблонов
#define ORT_CREATE_TENSOR(type, mem, ptr, cnt, shp, dims) \
    Ort::Value::CreateTensor<type>(mem, ptr, cnt, shp, dims)
#define ORT_GET_TENSOR_DATA(tensor, type) \
    tensor.GetTensorData<type>()

// ============================================================================
// Структуры данных
// ============================================================================
struct TensorTypeInfo {
    std::vector<char*> names;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<ONNXTensorElementDataType> elementTypes;
};

struct SessionData {
    Ort::Session* session = nullptr;
    char* modelPath = nullptr;
    TensorTypeInfo inputs;
    TensorTypeInfo outputs;
    bool isLoaded = false;
    char* lastErrorMessage = nullptr;
    std::vector<char*> metadataKeys;
    std::vector<char*> metadataValues;
};

std::map<int, SessionData> sessions;
int nextSessionId = 1;

// ============================================================================
// Вспомогательные функции
// ============================================================================
static void CopyStringToBuffer(const char* src, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return;
    if (!src) {
        buffer[0] = '\0';
        return;
    }
    strncpy(buffer, src, bufferSize - 1);
    buffer[bufferSize - 1] = '\0';
}

void SetSessionError(SessionData& data, const char* error) {
    if (data.lastErrorMessage) free(data.lastErrorMessage);
    data.lastErrorMessage = PLATFORM_STRDUP(error ? error : "Unknown error");
    fprintf(stderr, "ONNX Error (Session): %s\n", data.lastErrorMessage);
}

void ClearTensorTypeInfo(TensorTypeInfo& info) {
    for (auto name : info.names) free(name);
    info.names.clear();
    info.shapes.clear();
    info.elementTypes.clear();
}

void DestroySessionData(SessionData& data) {
    ClearTensorTypeInfo(data.inputs);
    ClearTensorTypeInfo(data.outputs);
    if (data.session) {
        delete data.session;
        data.session = nullptr;
    }
    if (data.modelPath) {
        free(data.modelPath);
        data.modelPath = nullptr;
    }
    if (data.lastErrorMessage) {
        free(data.lastErrorMessage);
        data.lastErrorMessage = nullptr;
    }
    for (auto key : data.metadataKeys) free(key);
    for (auto val : data.metadataValues) free(val);
    data.metadataKeys.clear();
    data.metadataValues.clear();
    data.isLoaded = false;
}

static int MapOnnxToLabVIEWType(ONNXTensorElementDataType onnxType) {
    switch (onnxType) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
#if ORT_API_VERSION >= 16
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
#endif
            return LV_DATA_TYPE_SGL;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return LV_DATA_TYPE_DBL;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
            return LV_DATA_TYPE_I8;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
            return LV_DATA_TYPE_I16;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            return LV_DATA_TYPE_I32;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            return LV_DATA_TYPE_I64;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
            return LV_DATA_TYPE_U8;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return LV_DATA_TYPE_U16;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return LV_DATA_TYPE_U32;

        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return LV_DATA_TYPE_U64;

        default:
            return LV_DATA_TYPE_UNKNOWN;
    }
}

static const char* GetOnnxTypeName(ONNXTensorElementDataType onnxType) {
    switch (onnxType) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:      return "FLOAT32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:     return "FLOAT64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:       return "INT8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:      return "INT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:      return "INT32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:      return "INT64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:      return "UINT8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:     return "UINT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:     return "UINT32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:     return "UINT64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:    return "FLOAT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:   return "BFLOAT16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:       return "BOOL";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:     return "STRING";
#if ORT_API_VERSION >= 16
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:   return "FLOAT8E4M3FN";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ: return "FLOAT8E4M3FNUZ";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:     return "FLOAT8E5M2";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ: return "FLOAT8E5M2FNUZ";
#endif
        default: return "UNKNOWN";
    }
}

static const char* GetLabVIEWTypeName(int lvType) {
    switch (lvType) {
        case LV_DATA_TYPE_SGL: return "SGL";
        case LV_DATA_TYPE_DBL: return "DBL";
        case LV_DATA_TYPE_I8:  return "I8";
        case LV_DATA_TYPE_I16: return "I16";
        case LV_DATA_TYPE_I32: return "I32";
        case LV_DATA_TYPE_I64: return "I64";
        case LV_DATA_TYPE_U8:  return "U8";
        case LV_DATA_TYPE_U16: return "U16";
        case LV_DATA_TYPE_U32: return "U32";
        case LV_DATA_TYPE_U64: return "U64";
        default:               return "UNKNOWN";
    }
}

static bool ResolveDynamicShape(SessionData& data, int inputIndex, int inputSize, std::vector<int64_t>& outShape) {
    outShape = data.inputs.shapes[inputIndex];
    size_t known_dims_product = 1;
    int unknown_dim_index = -1;
    int unknown_count = 0;

    for (size_t i = 0; i < outShape.size(); i++) {
        if (outShape[i] == -1) {
            unknown_dim_index = (int)i;
            unknown_count++;
        } else if (outShape[i] > 0) {
            known_dims_product *= outShape[i];
        }
    }

    if (unknown_count == 1 && unknown_dim_index >= 0 && known_dims_product > 0) {
        if (inputSize % known_dims_product != 0) {
            SetSessionError(data, "Input size does not match expected shape dimensions");
            return false;
        }
        outShape[unknown_dim_index] = inputSize / known_dims_product;
    } else if (unknown_count > 1) {
        SetSessionError(data, "Multiple dynamic dimensions (-1) in shape are not supported");
        return false;
    } else if (unknown_count == 0) {
        if ((size_t)inputSize != known_dims_product) {
            char error_msg[256];
            PLATFORM_SNPRINTF(error_msg, sizeof(error_msg),
                      "Input size mismatch: expected %zu, got %d",
                      known_dims_product, inputSize);
            SetSessionError(data, error_msg);
            return false;
        }
    }
    return true;
}

int InternalLoadModel(SessionData& data, const char* path) {
    try {
        if (data.session) {
            delete data.session;
            data.session = nullptr;
        }
        ClearTensorTypeInfo(data.inputs);
        ClearTensorTypeInfo(data.outputs);
        for (auto key : data.metadataKeys) free(key);
        for (auto val : data.metadataValues) free(val);
        data.metadataKeys.clear();
        data.metadataValues.clear();

        if (data.modelPath != path) {
            char* newPath = PLATFORM_STRDUP(path);
            if (data.modelPath) free(data.modelPath);
            data.modelPath = newPath;
        }

        Ort::SessionOptions sessionOptions;
        sessionOptions.SetIntraOpNumThreads(1);

#ifdef _WIN32
        std::wstring widePath = Utf8ToWide(path);
        data.session = new Ort::Session(env, widePath.c_str(), sessionOptions);
#else
        data.session = new Ort::Session(env, path, sessionOptions);
#endif

        // === ВХОДЫ ===
        size_t inputCount = data.session->GetInputCount();
        for (size_t i = 0; i < inputCount; i++) {
            auto namePtr = data.session->GetInputNameAllocated(i, allocator);
            data.inputs.names.push_back(PLATFORM_STRDUP(namePtr.get()));

            auto typeInfo = data.session->GetInputTypeInfo(i);
            auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            data.inputs.shapes.push_back(tensorInfo.GetShape());
            data.inputs.elementTypes.push_back(tensorInfo.GetElementType());
        }

        // === ВЫХОДЫ ===
        size_t outputCount = data.session->GetOutputCount();
        for (size_t i = 0; i < outputCount; i++) {
            auto namePtr = data.session->GetOutputNameAllocated(i, allocator);
            data.outputs.names.push_back(PLATFORM_STRDUP(namePtr.get()));

            auto typeInfo = data.session->GetOutputTypeInfo(i);
            auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            data.outputs.shapes.push_back(tensorInfo.GetShape());
            data.outputs.elementTypes.push_back(tensorInfo.GetElementType());
        }

        // === МЕТАДАННЫЕ ===
        try {
            Ort::ModelMetadata modelMetadata = data.session->GetModelMetadata();
            auto keysVec = modelMetadata.GetCustomMetadataMapKeysAllocated(allocator);
            size_t keysCount = keysVec.size();
            
            for (size_t i = 0; i < keysCount; i++) {
                const char* key = keysVec[i].get();
                data.metadataKeys.push_back(PLATFORM_STRDUP(key));
                 
                Ort::AllocatedStringPtr valPtr = modelMetadata.LookupCustomMetadataMapAllocated(key, allocator);
                if (valPtr.get()) {
                    data.metadataValues.push_back(PLATFORM_STRDUP(valPtr.get()));
                } else {
                    data.metadataValues.push_back(PLATFORM_STRDUP(" "));
                }
            }
        } catch (const Ort::Exception & e) {
            fprintf(stderr, "Warning: Could not read model metadata: %s\n", e.what());
        }

        data.isLoaded = true;
        return 0;
    } catch (const Ort::Exception & e) {
        SetSessionError(data, e.what());
        return -1;
    }
}

// ============================================================================
// Экспортируемые функции (C API)
// ============================================================================
extern "C" {

EXPORT_FUNCTION int CreateSession(const char* modelPath) {
    if (!modelPath) return -1;
    MutexLock lock(sessionMutex);
    int sessionId = nextSessionId++;
    SessionData data;
    sessions[sessionId] = data;
    
    int result = InternalLoadModel(sessions[sessionId], modelPath);
    if (result != 0) {
        DestroySessionData(sessions[sessionId]);
        sessions.erase(sessionId);
        return -1;
    }
    return sessionId;
}

EXPORT_FUNCTION int IsSessionLoaded(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    return sessions[sessionId].isLoaded ? 1 : 0;
}

EXPORT_FUNCTION int UnloadSession(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (data.session) { delete data.session; data.session = nullptr; }
    ClearTensorTypeInfo(data.inputs);
    ClearTensorTypeInfo(data.outputs);
    data.isLoaded = false;
    return 0;
}

EXPORT_FUNCTION int ReloadSession(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.modelPath) return -1;
    return InternalLoadModel(data, data.modelPath);
}

EXPORT_FUNCTION int DestroySession(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    DestroySessionData(sessions[sessionId]);
    sessions.erase(sessionId);
    return 0;
}

EXPORT_FUNCTION void DestroyAllSessions() {
    MutexLock lock(sessionMutex);
    for (auto & pair : sessions) {
        DestroySessionData(pair.second);
    }
    sessions.clear();
    nextSessionId = 1;
}

EXPORT_FUNCTION int GetInputCount(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    if (!sessions[sessionId].session) return 0;
    return (int)sessions[sessionId].session->GetInputCount();
}

EXPORT_FUNCTION int GetOutputCount(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    if (!sessions[sessionId].session) return 0;
    return (int)sessions[sessionId].session->GetOutputCount();
}

EXPORT_FUNCTION int GetInputName(int sessionId, int index, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || index < 0 || index >= (int)data.inputs.names.size()) return -1;
    CopyStringToBuffer(data.inputs.names[index], buffer, bufferSize);
    return 0;
}

EXPORT_FUNCTION int GetOutputName(int sessionId, int index, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || index < 0 || index >= (int)data.outputs.names.size()) return -1;
    CopyStringToBuffer(data.outputs.names[index], buffer, bufferSize);
    return 0;
}

EXPORT_FUNCTION int GetInputShapeDimCount(int sessionId, int inputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || inputIndex < 0 || inputIndex >= (int)data.inputs.shapes.size()) return 0;
    return (int)data.inputs.shapes[inputIndex].size();
}

EXPORT_FUNCTION int64_t GetInputShapeDim(int sessionId, int inputIndex, int dimIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || inputIndex < 0 || inputIndex >= (int)data.inputs.shapes.size()) return -1;
    if (dimIndex < 0 || dimIndex >= (int)data.inputs.shapes[inputIndex].size()) return -1;
    return data.inputs.shapes[inputIndex][dimIndex];
}

EXPORT_FUNCTION int GetOutputShapeDimCount(int sessionId, int outputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || outputIndex < 0 || outputIndex >= (int)data.outputs.shapes.size()) return 0;
    return (int)data.outputs.shapes[outputIndex].size();
}

EXPORT_FUNCTION int64_t GetOutputShapeDim(int sessionId, int outputIndex, int dimIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || outputIndex < 0 || outputIndex >= (int)data.outputs.shapes.size()) return -1;
    if (dimIndex < 0 || dimIndex >= (int)data.outputs.shapes[outputIndex].size()) return -1;
    return data.outputs.shapes[outputIndex][dimIndex];
}

// === ТИПЫ ДАННЫХ ONNX ===
EXPORT_FUNCTION int GetInputType(int sessionId, int inputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || inputIndex < 0 || inputIndex >= (int)data.inputs.elementTypes.size()) return -1;
    return (int)data.inputs.elementTypes[inputIndex];
}

EXPORT_FUNCTION int GetOutputType(int sessionId, int outputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || outputIndex < 0 || outputIndex >= (int)data.outputs.elementTypes.size()) return -1;
    return (int)data.outputs.elementTypes[outputIndex];
}

EXPORT_FUNCTION int GetInputTypeString(int sessionId, int inputIndex, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || inputIndex < 0 || inputIndex >= (int)data.inputs.elementTypes.size()) return -1;
    CopyStringToBuffer(GetOnnxTypeName(data.inputs.elementTypes[inputIndex]), buffer, bufferSize);
    return 0;
}

EXPORT_FUNCTION int GetOutputTypeString(int sessionId, int outputIndex, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || outputIndex < 0 || outputIndex >= (int)data.outputs.elementTypes.size()) return -1;
    CopyStringToBuffer(GetOnnxTypeName(data.outputs.elementTypes[outputIndex]), buffer, bufferSize);
    return 0;
}

// === РЕКОМЕНДУЕМЫЕ ТИПЫ ДАННЫХ LABVIEW ===
EXPORT_FUNCTION int GetInputLabVIEWType(int sessionId, int inputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return LV_DATA_TYPE_UNKNOWN;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || inputIndex < 0 || inputIndex >= (int)data.inputs.elementTypes.size()) {
        return LV_DATA_TYPE_UNKNOWN;
    }
    return MapOnnxToLabVIEWType(data.inputs.elementTypes[inputIndex]);
}

EXPORT_FUNCTION int GetOutputLabVIEWType(int sessionId, int outputIndex) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return LV_DATA_TYPE_UNKNOWN;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || outputIndex < 0 || outputIndex >= (int)data.outputs.elementTypes.size()) {
        return LV_DATA_TYPE_UNKNOWN;
    }
    return MapOnnxToLabVIEWType(data.outputs.elementTypes[outputIndex]);
}

EXPORT_FUNCTION int GetInputLabVIEWTypeString(int sessionId, int inputIndex, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    int lvType = GetInputLabVIEWType(sessionId, inputIndex);
    CopyStringToBuffer(GetLabVIEWTypeName(lvType), buffer, bufferSize);
    return (lvType == LV_DATA_TYPE_UNKNOWN) ? -1 : 0;
}

EXPORT_FUNCTION int GetOutputLabVIEWTypeString(int sessionId, int outputIndex, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    int lvType = GetOutputLabVIEWType(sessionId, outputIndex);
    CopyStringToBuffer(GetLabVIEWTypeName(lvType), buffer, bufferSize);
    return (lvType == LV_DATA_TYPE_UNKNOWN) ? -1 : 0;
}


// === ОРИГИНАЛЬНАЯ ФУНКЦИЯ RunInferenceSGL (БЕЗ ИЗМЕНЕНИЙ) ===
EXPORT_FUNCTION int RunInferenceSGL(int sessionId, int inputIndex, float* inputBuffer, int inputSize, 
                                    int outputIndex, float* outputBuffer, int outputSize) {
    MutexLock lock(sessionMutex);
    
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.session) return -1;
    if (inputIndex >= (int)data.inputs.names.size() || outputIndex >= (int)data.outputs.names.size()) return -1;

    try {
        std::vector<int64_t> shape = data.inputs.shapes[inputIndex];
        size_t known_dims_product = 1;
        int unknown_dim_index = -1;
        int unknown_count = 0;
        
        for (size_t i = 0; i < shape.size(); i++) {
            if (shape[i] == -1) {
                unknown_dim_index = (int)i;
                unknown_count++;
            } else if (shape[i] > 0) {
                known_dims_product *= shape[i];
            }
        }
        
        if (unknown_count == 1 && unknown_dim_index >= 0 && known_dims_product > 0) {
            if (inputSize % known_dims_product != 0) {
                SetSessionError(data, "Input size does not match expected shape dimensions");
                return -1;
            }
            shape[unknown_dim_index] = inputSize / known_dims_product;
        } else if (unknown_count > 1) {
            SetSessionError(data, "Multiple dynamic dimensions (-1) in shape are not supported");
            return -1;
        } else if (unknown_count == 0) {
            size_t expected_size = known_dims_product;
            if ((size_t)inputSize != expected_size) {
                char error_msg[256];
                PLATFORM_SNPRINTF(error_msg, sizeof(error_msg), 
                          "Input size mismatch: expected %zu, got %d", 
                          expected_size, inputSize);
                SetSessionError(data, error_msg);
                return -1;
            }
        }

        auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memoryInfo, inputBuffer, inputSize, shape.data(), shape.size());

        const char* inputNamesArr[] = {data.inputs.names[inputIndex]};
        const char* outputNamesArr[] = {data.outputs.names[outputIndex]};

        auto outputTensors = data.session->Run(
            Ort::RunOptions{nullptr}, 
            inputNamesArr, &inputTensor, 1, 
            outputNamesArr, 1);
        
        float* outputData = outputTensors[0].GetTensorMutableData<float>();
        memcpy(outputBuffer, outputData, outputSize * sizeof(float));
        
        return 0;
        
    } catch (const Ort::Exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (const std::exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (...) {
        SetSessionError(data, "Unknown error in RunInferenceSGL");
        return -1;
    }
}

// === НОВАЯ УНИВЕРСАЛЬНАЯ ФУНКЦИЯ RunInference (ПОКА НА БАЗЕ SGL С АВТО-КОНВЕРТАЦИЕЙ) ===
EXPORT_FUNCTION int RunInference(int sessionId, int inputIndex, float* inputBuffer, int inputSize, 
                                 int outputIndex, float* outputBuffer, int outputSize) {
    MutexLock lock(sessionMutex);
    
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.session || !data.isLoaded) return -1;

    if (inputIndex < 0 || inputIndex >= (int)data.inputs.names.size() ||
        outputIndex < 0 || outputIndex >= (int)data.outputs.names.size()) {
        SetSessionError(data, "Invalid input or output index");
        return -1;
    }

    if (!inputBuffer || !outputBuffer || inputSize <= 0 || outputSize <= 0) {
        SetSessionError(data, "Invalid input/output buffer or size");
        return -1;
    }

    try {
        std::vector<int64_t> shape;
        if (!ResolveDynamicShape(data, inputIndex, inputSize, shape)) {
            return -1;
        }

        auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        ONNXTensorElementDataType inType = data.inputs.elementTypes[inputIndex];

        std::vector<Ort::Float16_t> fp16Input;
        std::vector<Ort::BFloat16_t> bf16Input;
        Ort::Value inputTensor{nullptr};

        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo, inputBuffer, inputSize, shape.data(), shape.size());
        } else if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            fp16Input.resize(inputSize);
            for (int i = 0; i < inputSize; i++) {
                fp16Input[i] = Ort::Float16_t(inputBuffer[i]);
            }
            inputTensor = Ort::Value::CreateTensor<Ort::Float16_t>(
                memoryInfo, fp16Input.data(), fp16Input.size(), shape.data(), shape.size());
        } else if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            bf16Input.resize(inputSize);
            for (int i = 0; i < inputSize; i++) {
                bf16Input[i] = Ort::BFloat16_t(inputBuffer[i]);
            }
            inputTensor = Ort::Value::CreateTensor<Ort::BFloat16_t>(
                memoryInfo, bf16Input.data(), bf16Input.size(), shape.data(), shape.size());
        } else {
            SetSessionError(data, "Unsupported input tensor type for RunInference (SGL)");
            return -1;
        }

        const char* inputNamesArr[] = {data.inputs.names[inputIndex]};
        const char* outputNamesArr[] = {data.outputs.names[outputIndex]};

        auto outputTensors = data.session->Run(
            Ort::RunOptions{nullptr}, 
            inputNamesArr, &inputTensor, 1, 
            outputNamesArr, 1);

        auto outInfo = outputTensors[0].GetTensorTypeAndShapeInfo();
        size_t actualOutElements = outInfo.GetElementCount();
        if (actualOutElements > (size_t)outputSize) {
            char error_msg[256];
            PLATFORM_SNPRINTF(error_msg, sizeof(error_msg),
                      "Output buffer too small: need %zu, have %d",
                      actualOutElements, outputSize);
            SetSessionError(data, error_msg);
            return -1;
        }

        ONNXTensorElementDataType outType = outInfo.GetElementType();
        if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const float* outData = outputTensors[0].GetTensorData<float>();
            memcpy(outputBuffer, outData, actualOutElements * sizeof(float));
        } else if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const Ort::Float16_t* outData = outputTensors[0].GetTensorData<Ort::Float16_t>();
            for (size_t i = 0; i < actualOutElements; i++) {
                outputBuffer[i] = outData[i].ToFloat();
            }
        } else if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            const Ort::BFloat16_t* outData = outputTensors[0].GetTensorData<Ort::BFloat16_t>();
            for (size_t i = 0; i < actualOutElements; i++) {
                outputBuffer[i] = outData[i].ToFloat();
            }
        } else {
            SetSessionError(data, "Unsupported output tensor type for RunInference (SGL)");
            return -1;
        }

        return 0;

    } catch (const Ort::Exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (const std::exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (...) {
        SetSessionError(data, "Unknown error in RunInference");
        return -1;
    }
}

EXPORT_FUNCTION int RunInferenceAllOutputs(int sessionId, int inputIndex, float* inputBuffer, int inputSize,
                                           int outputCount, float* outputBuffer, int outputBufferSize,
                                           int* outputSizes) {
    MutexLock lock(sessionMutex);

    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.session || !data.isLoaded) return -1;

    if (inputIndex < 0 || inputIndex >= (int)data.inputs.names.size()) {
        SetSessionError(data, "Invalid inputIndex");
        return -1;
    }

    if (outputCount <= 0 || outputCount > (int)data.outputs.names.size()) {
        SetSessionError(data, "Invalid outputCount");
        return -1;
    }

    if (!inputBuffer || !outputBuffer || inputSize <= 0 || outputBufferSize <= 0) {
        SetSessionError(data, "Invalid input/output buffer or size");
        return -1;
    }

    try {
        std::vector<int64_t> shape;
        if (!ResolveDynamicShape(data, inputIndex, inputSize, shape)) {
            return -1;
        }

        auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        ONNXTensorElementDataType inType = data.inputs.elementTypes[inputIndex];

        std::vector<Ort::Float16_t> fp16Input;
        std::vector<Ort::BFloat16_t> bf16Input;
        Ort::Value inputTensor{nullptr};

        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo, inputBuffer, inputSize, shape.data(), shape.size());
        } else if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            fp16Input.resize(inputSize);
            for (int i = 0; i < inputSize; i++) {
                fp16Input[i] = Ort::Float16_t(inputBuffer[i]);
            }
            inputTensor = ORT_CREATE_TENSOR(
                Ort::Float16_t, memoryInfo, fp16Input.data(), fp16Input.size(), shape.data(), shape.size());
        } else if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
            bf16Input.resize(inputSize);
            for (int i = 0; i < inputSize; i++) {
                bf16Input[i] = Ort::BFloat16_t(inputBuffer[i]);
            }
            inputTensor = ORT_CREATE_TENSOR(
                Ort::BFloat16_t, memoryInfo, bf16Input.data(), bf16Input.size(), shape.data(), shape.size());
        } else {
            SetSessionError(data, "Unsupported input tensor type for RunInferenceAllOutputs");
            return -1;
        }

        std::vector<const char*> outputNamesArr(outputCount);
        for (int i = 0; i < outputCount; i++) {
            outputNamesArr[i] = data.outputs.names[i];
        }

        const char* inputNamesArr[] = {data.inputs.names[inputIndex]};

        auto outputTensors = data.session->Run(
            Ort::RunOptions{nullptr},
            inputNamesArr, &inputTensor, 1,
            outputNamesArr.data(), outputCount);

        int currentOffset = 0;

        for (int i = 0; i < outputCount; i++) {
            auto info = outputTensors[i].GetTensorTypeAndShapeInfo();
            int elemCountInt = (int)info.GetElementCount();
            ONNXTensorElementDataType outType = info.GetElementType();

            if (outputSizes) {
                outputSizes[i] = elemCountInt;
            }

            if (currentOffset + elemCountInt > outputBufferSize) {
                char error_msg[256];
                PLATFORM_SNPRINTF(error_msg, sizeof(error_msg),
                          "Output buffer too small: need %d, have %d",
                          currentOffset + elemCountInt, outputBufferSize);
                SetSessionError(data, error_msg);
                return -1;
            }

            if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const float* srcData = ORT_GET_TENSOR_DATA(outputTensors[i], float);
                memcpy(outputBuffer + currentOffset, srcData, elemCountInt * sizeof(float));
            } else if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                const Ort::Float16_t* srcData = ORT_GET_TENSOR_DATA(outputTensors[i], Ort::Float16_t);
                for (int j = 0; j < elemCountInt; j++) {
                    outputBuffer[currentOffset + j] = srcData[j].ToFloat();
                }
            } else if (outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
                const Ort::BFloat16_t* srcData = ORT_GET_TENSOR_DATA(outputTensors[i], Ort::BFloat16_t);
                for (int j = 0; j < elemCountInt; j++) {
                    outputBuffer[currentOffset + j] = srcData[j].ToFloat();
                }
            } else {
                SetSessionError(data, "Unsupported output tensor type in RunInferenceAllOutputs");
                return -1;
            }

            currentOffset += elemCountInt;
        }

        return 0;

    } catch (const Ort::Exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (const std::exception & e) {
        SetSessionError(data, e.what());
        return -1;
    } catch (...) {
        SetSessionError(data, "Unknown error in RunInferenceAllOutputs");
        return -1;
    }
}

// === МЕТАДАННЫЕ ===
EXPORT_FUNCTION int GetMetadataCount(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return 0;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded) return 0;
    return (int)data.metadataKeys.size();
}

EXPORT_FUNCTION int GetMetadataKey(int sessionId, int index, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded || index < 0 || index >= (int)data.metadataKeys.size()) return -1;
    CopyStringToBuffer(data.metadataKeys[index], buffer, bufferSize);
    return 0;
}

EXPORT_FUNCTION int GetMetadataValue(int sessionId, const char* key, char* buffer, int bufferSize) {
    if (!key || !buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];
    if (!data.isLoaded) return -1;

    for (size_t i = 0; i < data.metadataKeys.size(); i++) {
        if (strcmp(data.metadataKeys[i], key) == 0) {
            CopyStringToBuffer(data.metadataValues[i], buffer, bufferSize);
            return 0;
        }
    }
    return -1;
}

// === ОШИБКИ ===
EXPORT_FUNCTION int GetLastErrorMessage(int sessionId, char* buffer, int bufferSize) {
    if (!buffer || bufferSize <= 0) return -1;
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return -1;
    SessionData & data = sessions[sessionId];

    if (!data.lastErrorMessage) {
        CopyStringToBuffer("No error", buffer, bufferSize);
        return 0;
    }

    CopyStringToBuffer(data.lastErrorMessage, buffer, bufferSize);
    return 0;
}

EXPORT_FUNCTION void ClearLastError(int sessionId) {
    MutexLock lock(sessionMutex);
    if (sessions.find(sessionId) == sessions.end()) return;
    SessionData & data = sessions[sessionId];
    if (data.lastErrorMessage) {
        free(data.lastErrorMessage);
        data.lastErrorMessage = nullptr;
    }
}

} // extern "C"


