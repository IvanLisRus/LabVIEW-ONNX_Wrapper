/**
 * @file wrapper.h
 * @platform Linux x64 / Windows x64
 * @calling_convention C (cdecl)
 * @thread_safety Все функции потокобезопасны (внутренний мьютекс)
 */

#ifndef ONNX_WRAPPER_H
#define ONNX_WRAPPER_H

#include <stdint.h>

#ifdef _WIN32
    #define EXPORT_FUNCTION __declspec(dllexport)
#else
    #define EXPORT_FUNCTION __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * КОНСТАНТЫ ТИПОВ ДАННЫХ ONNX (соответствуют ONNXTensorElementDataType)
 * ============================================================================
 * Эти коды возвращаются функциями GetInputType и GetOutputType
 */
#ifndef ONNX_C_API_H
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED      0
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT          1   /* Float32 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8          2   /* UInt8 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8           3   /* Int8 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16         4   /* UInt16 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16          5   /* Int16 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32          6   /* Int32 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64          7   /* Int64 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING         8   /* String (UTF-8) */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL           9   /* Boolean (1 байт) */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16        10  /* Float16 (IEEE 754 half) */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE         11  /* Float64 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32         12  /* UInt32 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64         13  /* UInt64 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64      14  /* Complex64 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128     15  /* Complex128 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16       16  /* BFloat16 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN   17  /* Float8 E4M3FN */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ 18  /* Float8 E4M3FNUZ */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2     19  /* Float8 E5M2 */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ 20  /* Float8 E5M2FNUZ */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4          21  /* UInt4 (packed) */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4           22  /* Int4 (packed) */
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1     23  /* Float4 E2M1 (packed) */
#endif

/* ============================================================================
 * КОНСТАНТЫ РЕКОМЕНДУЕМЫХ ТИПОВ ДАННЫХ LABVIEW
 * ============================================================================
 * Эти коды возвращаются функциями GetInputLabVIEWType и GetOutputLabVIEWType
 */
#define LV_DATA_TYPE_UNKNOWN  0
#define LV_DATA_TYPE_SGL      1   /* Single Precision Float (Float32) */
#define LV_DATA_TYPE_DBL      2   /* Double Precision Float (Float64) */
#define LV_DATA_TYPE_I8       3   /* Byte Signed Integer (Int8) */
#define LV_DATA_TYPE_I16      4   /* Word Signed Integer (Int16) */
#define LV_DATA_TYPE_I32      5   /* Long Signed Integer (Int32) */
#define LV_DATA_TYPE_I64      6   /* Quad Signed Integer (Int64) */
#define LV_DATA_TYPE_U8       7   /* Byte Unsigned Integer (UInt8 / Bool) */
#define LV_DATA_TYPE_U16      8   /* Word Unsigned Integer (UInt16) */
#define LV_DATA_TYPE_U32      9   /* Long Unsigned Integer (UInt32) */
#define LV_DATA_TYPE_U64      10  /* Quad Unsigned Integer (UInt64) */

/* ============================================================================
 * УПРАВЛЕНИЕ СЕССИЯМИ
 * ============================================================================ */

EXPORT_FUNCTION int CreateSession(const char* modelPath);
EXPORT_FUNCTION int IsSessionLoaded(int sessionId);
EXPORT_FUNCTION int UnloadSession(int sessionId);
EXPORT_FUNCTION int ReloadSession(int sessionId);
EXPORT_FUNCTION int DestroySession(int sessionId);
EXPORT_FUNCTION void DestroyAllSessions(void);

/* ============================================================================
 * ИНТРОСПЕКЦИЯ МОДЕЛИ - КОЛИЧЕСТВО И ИМЕНА
 * ============================================================================ */

EXPORT_FUNCTION int GetInputCount(int sessionId);
EXPORT_FUNCTION int GetOutputCount(int sessionId);
EXPORT_FUNCTION int GetInputName(int sessionId, int index, char* buffer, int bufferSize);
EXPORT_FUNCTION int GetOutputName(int sessionId, int index, char* buffer, int bufferSize);

/* ============================================================================
 * ИНТРОСПЕКЦИЯ МОДЕЛИ - ФОРМА ТЕНЗОРА (SHAPE)
 * ============================================================================ */

EXPORT_FUNCTION int GetInputShapeDimCount(int sessionId, int inputIndex);
EXPORT_FUNCTION int64_t GetInputShapeDim(int sessionId, int inputIndex, int dimIndex);
EXPORT_FUNCTION int GetOutputShapeDimCount(int sessionId, int outputIndex);
EXPORT_FUNCTION int64_t GetOutputShapeDim(int sessionId, int outputIndex, int dimIndex);

/* ============================================================================
 * ИНТРОСПЕКЦИЯ МОДЕЛИ - ТИПЫ ДАННЫХ (ONNX И LABVIEW)
 * ============================================================================ */

EXPORT_FUNCTION int GetInputType(int sessionId, int inputIndex);
EXPORT_FUNCTION int GetOutputType(int sessionId, int outputIndex);
EXPORT_FUNCTION int GetInputTypeString(int sessionId, int inputIndex, char* buffer, int bufferSize);
EXPORT_FUNCTION int GetOutputTypeString(int sessionId, int outputIndex, char* buffer, int bufferSize);

EXPORT_FUNCTION int GetInputLabVIEWType(int sessionId, int inputIndex);
EXPORT_FUNCTION int GetOutputLabVIEWType(int sessionId, int outputIndex);
EXPORT_FUNCTION int GetInputLabVIEWTypeString(int sessionId, int inputIndex, char* buffer, int bufferSize);
EXPORT_FUNCTION int GetOutputLabVIEWTypeString(int sessionId, int outputIndex, char* buffer, int bufferSize);

/* ============================================================================
 * ИНФЕРЕНС (ВЫПОЛНЕНИЕ МОДЕЛИ)
 * ============================================================================ */

/**
 * @brief Универсальный инференс для всех входов и выходов модели через плоские U8-буферы.
 *
 * @param sessionId            [IN]  ID сессии
 * @param inputBuffer          [IN]  Единый массив байт (U8, little-endian) со всеми входами подряд
 * @param inputBufferByteSize  [IN]  Общий размер inputBuffer в байтах
 * @param inputElementCounts   [IN]  Массив количества элементов для каждого входа (длина = inputCount)
 * @param inputCount           [IN]  Количество входов модели
 * @param outputBuffer         [OUT] Выделенный в LabVIEW буфер байт (U8) для всех выходов
 * @param outputBufferByteSize [IN]  Размер выделенного outputBuffer в байтах
 * @param outputElementCounts  [OUT] Массив количества элементов для каждого выхода (длина = outputCount)
 * @param outputByteSizes      [OUT] Массив размеров каждого выхода в байтах (длина = outputCount)
 * @param outputCount          [IN]  Количество выходов модели
 *
 * @return 0 при успехе, -1 при ошибке
 */
EXPORT_FUNCTION int RunInference(
    int sessionId,
    const uint8_t* inputBuffer,
    int inputBufferByteSize,
    const int* inputElementCounts,
    int inputCount,
    uint8_t* outputBuffer,
    int outputBufferByteSize,
    int* outputElementCounts,
    int* outputByteSizes,
    int outputCount
);

/**
 * @brief Базовый инференс для SGL (Float32) буферов (оставлен для обратной совместимости).
 */
EXPORT_FUNCTION int RunInferenceSGL(int sessionId, int inputIndex, float* inputBuffer, int inputSize, 
                                    int outputIndex, float* outputBuffer, int outputSize);

/**
 * @brief Инференс всех выходов в один SGL буфер (оставлен для обратной совместимости).
 */
EXPORT_FUNCTION int RunInferenceAllOutputs(int sessionId, int inputIndex, float* inputBuffer, int inputSize,
                                           int outputCount, float* outputBuffer, int outputBufferSize,
                                           int* outputSizes);

/* ============================================================================
 * МЕТАДАННЫЕ МОДЕЛИ И ОБРАБОТКА ОШИБОК
 * ============================================================================ */

EXPORT_FUNCTION int GetMetadataCount(int sessionId);
EXPORT_FUNCTION int GetMetadataKey(int sessionId, int index, char* buffer, int bufferSize);
EXPORT_FUNCTION int GetMetadataValue(int sessionId, const char* key, char* buffer, int bufferSize);

EXPORT_FUNCTION int GetLastErrorMessage(int sessionId, char* buffer, int bufferSize);
EXPORT_FUNCTION void ClearLastError(int sessionId);

#ifdef __cplusplus
}
#endif

#endif /* ONNX_WRAPPER_H */

