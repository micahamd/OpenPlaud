import { Capacitor } from "@capacitor/core";
import { ApiError, httpApi } from "./httpClient";
import { iosNativeApi } from "./iosNativeClient";

export { ApiError };

export function isIosNative(): boolean {
  return Capacitor.isNativePlatform() && Capacitor.getPlatform() === "ios";
}

export const api: typeof httpApi = isIosNative() ? iosNativeApi : httpApi;
