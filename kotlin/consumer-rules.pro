# Applied to every app that depends on ai.desertant:core, which is every app
# using a model SDK (they depend on it through `api`). R8 and ProGuard both read
# this file; an app needs no rules of its own for these SDKs.
#
# The Swift natives find the Kotlin side by name, through lookups R8 cannot see.
# These two rules keep exactly that and nothing else: the rest of the SDKs is
# ordinary Kotlin that R8 may shrink, rename and optimize.
#
# Checked against the shipped output by Tools/android/r8_check.py, and run on a
# device by the consumer fixture (androidconsumer/app, SmokeInstrumentation).

# Host callbacks. HostBridge (Sources/HostBridge/JNI.swift) calls
# FindClass("ai/desertant/DesertAntNative") and then GetStaticMethodID by name
# and signature. Every public static method is kept, so a new callback needs no
# rule. A lookup that misses is not an error for the optional ones: Swift
# clears the exception and the feature (downloads, licensing, logging) stops
# working without a crash, which is why this is checked on the output.
-keep class ai.desertant.DesertAntNative { public static <methods>; }

# Model bridges. Each model's Swift library exports
# Java_ai_desertant_<model>_<Model>Native_<method>, which the JVM resolves by
# the class and native method names. Only the names are kept: the class and its
# natives still go when an app never uses that model.
-keepclasseswithmembernames class ai.desertant.** { native <methods>; }
