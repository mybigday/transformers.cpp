package com.fugood.transformerscpp;

import androidx.annotation.NonNull;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.bridge.ReactContextBaseJavaModule;
import com.facebook.react.bridge.ReactMethod;
import com.facebook.react.turbomodule.core.CallInvokerHolderImpl;

public class TransformersCppModule extends ReactContextBaseJavaModule {
  public TransformersCppModule(ReactApplicationContext context) {
    super(context);
  }

  @NonNull
  @Override
  public String getName() {
    return "TransformersCpp";
  }

  private static native void nativeInstall(long runtime, CallInvokerHolderImpl invoker);

  /** Returns what went wrong, or null. */
  @ReactMethod(isBlockingSynchronousMethod = true)
  public String install() {
    try {
      System.loadLibrary("transformers-react-native");
      ReactApplicationContext context = getReactApplicationContext();
      nativeInstall(
          context.getJavaScriptContextHolder().get(),
          (CallInvokerHolderImpl) context.getJSCallInvokerHolder());
      return null;
    } catch (Throwable e) {
      return String.valueOf(e.getMessage());
    }
  }
}
