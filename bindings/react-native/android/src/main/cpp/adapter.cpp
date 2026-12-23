#include "install.h"

#include <ReactCommon/CallInvokerHolder.h>
#include <fbjni/fbjni.h>

using namespace facebook;

struct Module : jni::JavaClass<Module> {
    static constexpr auto kJavaDescriptor = "Lcom/fugood/transformerscpp/TransformersCppModule;";

    static void install(jni::alias_ref<jclass>, jlong runtime, jni::alias_ref<react::CallInvokerHolder::javaobject> invoker) {
        transformers::react_native::install(*reinterpret_cast<jsi::Runtime *>(runtime), invoker->cthis()->getCallInvoker(), nullptr);
    }
};

JNIEXPORT jint JNI_OnLoad(JavaVM * vm, void *) {
    return jni::initialize(vm, [] { Module::javaClassStatic()->registerNatives({ makeNativeMethod("nativeInstall", Module::install) }); });
}
