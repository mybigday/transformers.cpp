#import "install.h"
#import "onnxruntime_c_api.h"

#import <React/RCTBridge+Private.h>
#import <React/RCTBridgeModule.h>
#import <ReactCommon/RCTTurboModule.h>

@interface TransformersCpp : NSObject <RCTBridgeModule>
@end

@implementation TransformersCpp

@synthesize bridge = _bridge;

RCT_EXPORT_MODULE(TransformersCpp)

// Returns what went wrong, or nil.
RCT_EXPORT_BLOCKING_SYNCHRONOUS_METHOD(install) {
  auto *runtime = static_cast<facebook::jsi::Runtime *>(((RCTCxxBridge *)_bridge).runtime);
  if (!runtime) return @"there is no JavaScript runtime";
  try {
    transformers::react_native::install(*runtime, _bridge.jsCallInvoker, OrtGetApiBase());
  } catch (const std::exception &e) {
    return @(e.what());
  }
  return nil;
}

@end
