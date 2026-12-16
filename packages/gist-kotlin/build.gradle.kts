// Android library (AAR) for Gist: ai.desertant:gist. Everything structural comes
// from the ai.desertant.model-sdk convention plugin (gradle-plugin/).
plugins { id("ai.desertant.model-sdk") }

desertAntSdk {
    description = "On-device content topic tagging for Android: multi-label topics from a fixed " +
        "36-topic taxonomy across 101 languages, fully on device."
}

dependencies {
    testImplementation(libs.junit)
}

android {
    sourceSets.getByName("androidTest").assets.srcDir(rootDir.resolve("Tests/GistTests/Resources"))
}
