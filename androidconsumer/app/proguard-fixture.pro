# The fixture's own callers. The app has no entry point, so without this R8
# would remove them and, with them, every SDK call they make. Nothing here
# names an SDK class: what survives of the SDKs is what their consumer rules
# and reachability from these callers keep, as in a customer's app.
-keep class ai.desertant.consumer.** { *; }
