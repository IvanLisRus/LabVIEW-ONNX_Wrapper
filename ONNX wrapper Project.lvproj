<?xml version='1.0' encoding='UTF-8'?>
<Project Type="Project" LVVersion="17008000">
	<Property Name="CCSymbols" Type="Str"></Property>
	<Property Name="NI.LV.All.SaveVersion" Type="Str">17.0</Property>
	<Property Name="NI.LV.All.SourceOnly" Type="Bool">true</Property>
	<Property Name="NI.Project.Description" Type="Str"></Property>
	<Item Name="My Computer" Type="My Computer">
		<Property Name="server.app.propertiesEnabled" Type="Bool">true</Property>
		<Property Name="server.control.propertiesEnabled" Type="Bool">true</Property>
		<Property Name="server.tcp.enabled" Type="Bool">false</Property>
		<Property Name="server.tcp.port" Type="Int">0</Property>
		<Property Name="server.tcp.serviceName" Type="Str">My Computer/VI Server</Property>
		<Property Name="server.tcp.serviceName.default" Type="Str">My Computer/VI Server</Property>
		<Property Name="server.vi.callsEnabled" Type="Bool">true</Property>
		<Property Name="server.vi.propertiesEnabled" Type="Bool">true</Property>
		<Property Name="specify.custom.address" Type="Bool">false</Property>
		<Item Name="synthetic_onnx" Type="Folder">
			<Item Name="synthetic_in(float32_float64_uint8_int8_uint16)_out(int16_uint32_int32_uint64_int64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(float32_float64_uint8_int8_uint16)_out(int16_uint32_int32_uint64_int64).onnx"/>
			<Item Name="synthetic_in(float64_uint8_int8)_out(float32_uint16).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(float64_uint8_int8)_out(float32_uint16).onnx"/>
			<Item Name="synthetic_in(int8_int16)_out(int32_int64_float32).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(int8_int16)_out(int32_int64_float32).onnx"/>
			<Item Name="synthetic_in(int8_int16_int32_int64)_out(float32_float64_uint8_uint16).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(int8_int16_int32_int64)_out(float32_float64_uint8_uint16).onnx"/>
			<Item Name="synthetic_in(uint8_uint16)_out(uint32_uint64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(uint8_uint16)_out(uint32_uint64).onnx"/>
			<Item Name="synthetic_in(uint8_uint16_uint32_uint64)_out(int8_int16_int32).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(uint8_uint16_uint32_uint64)_out(int8_int16_int32).onnx"/>
			<Item Name="synthetic_in(uint16_int16)_out(uint8_int8_float32_float64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(uint16_int16)_out(uint8_int8_float32_float64).onnx"/>
			<Item Name="synthetic_in(uint32_int32_float32_float64)_out(uint64_int64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(uint32_int32_float32_float64)_out(uint64_int64).onnx"/>
			<Item Name="synthetic_in(uint64_int64_float32)_out(uint32_int32_float64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in(uint64_int64_float32)_out(uint32_int32_float64).onnx"/>
			<Item Name="synthetic_in_out(float32).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(float32).onnx"/>
			<Item Name="synthetic_in_out(float64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(float64).onnx"/>
			<Item Name="synthetic_in_out(int8).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(int8).onnx"/>
			<Item Name="synthetic_in_out(int16).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(int16).onnx"/>
			<Item Name="synthetic_in_out(int32).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(int32).onnx"/>
			<Item Name="synthetic_in_out(int64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(int64).onnx"/>
			<Item Name="synthetic_in_out(uint8).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(uint8).onnx"/>
			<Item Name="synthetic_in_out(uint16).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(uint16).onnx"/>
			<Item Name="synthetic_in_out(uint32).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(uint32).onnx"/>
			<Item Name="synthetic_in_out(uint64).onnx" Type="Document" URL="../synthetic_onnx/synthetic_in_out(uint64).onnx"/>
		</Item>
		<Item Name="wrapper_labview" Type="Folder">
			<Item Name="wrapper_labview.lvlib" Type="Library" URL="../wrapper_labview/wrapper_labview.lvlib"/>
			<Item Name="wrapper_test.lvlib" Type="Library" URL="../wrapper_test/wrapper_test.lvlib"/>
		</Item>
		<Item Name="wrapper_library" Type="Folder">
			<Item Name="code" Type="Folder">
				<Item Name="CMakeLists.txt" Type="Document" URL="../wrapper_library/code/CMakeLists.txt"/>
				<Item Name="wrapper.cpp" Type="Document" URL="../wrapper_library/code/wrapper.cpp"/>
				<Item Name="wrapper.h" Type="Document" URL="../wrapper_library/code/wrapper.h"/>
			</Item>
			<Item Name="x64_linux" Type="Folder">
				<Item Name="libonnx_wrapper.so" Type="Document" URL="../wrapper_library/x64_linux/libonnx_wrapper.so"/>
				<Item Name="libonnxruntime.so.1" Type="Document" URL="../wrapper_library/x64_linux/libonnxruntime.so.1"/>
				<Item Name="libonnxruntime_providers_shared.so" Type="Document" URL="../wrapper_library/x64_linux/libonnxruntime_providers_shared.so"/>
			</Item>
			<Item Name="x64_windows" Type="Folder">
				<Item Name="libonnx_wrapper.dll" Type="Document" URL="../wrapper_library/x64_windows/libonnx_wrapper.dll"/>
				<Item Name="onnxruntime.dll" Type="Document" URL="../wrapper_library/x64_windows/onnxruntime.dll"/>
				<Item Name="onnxruntime_providers_shared.dll" Type="Document" URL="../wrapper_library/x64_windows/onnxruntime_providers_shared.dll"/>
			</Item>
		</Item>
		<Item Name="Dependencies" Type="Dependencies"/>
		<Item Name="Build Specifications" Type="Build"/>
	</Item>
</Project>
