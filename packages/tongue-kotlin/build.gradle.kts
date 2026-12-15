// Android library (AAR) for Tongue: ai.desertant:tongue. Everything structural
// comes from the ai.desertant.model-sdk convention plugin (gradle-plugin/).
//
// The model is the Swift core in this artifact's native library, built on the
// base core: no model store and no LiteRT. The 2 MB int8 model ships in the AAR
// as a classpath resource.
plugins { id("ai.desertant.model-sdk") }

desertAntSdk {
    description = "On-device language identification for short text on Android, across 84 languages."
}
