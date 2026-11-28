"""探测 TensorRT 11.x 的 API 形状：枚举成员与 BuilderConfig 方法。"""
import tensorrt as trt

print("TRT", trt.__version__)

for enum_name in ("BuilderFlag", "NetworkDefinitionCreationFlag", "MemoryPoolType", "TrtPrecision"):
    enum = getattr(trt, enum_name, None)
    if enum is None:
        print(f"\n{enum_name}: <absent>")
        continue
    members = [m for m in dir(enum) if not m.startswith("_")]
    print(f"\n{enum_name}: {members}")

print("\nBuilderConfig methods:")
cfg_methods = [m for m in dir(trt.BuilderConfig) if not m.startswith("_")]
print(cfg_methods)

print("\nBuilder methods:")
print([m for m in dir(trt.Builder) if not m.startswith("_")])

print("\nNetworkDefinition precision-ish methods:")
print([m for m in dir(trt.INetworkDefinition) if not m.startswith("_")])
