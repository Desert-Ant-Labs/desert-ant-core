plugins {
    id("com.android.application")
}

val sdkVersion = rootDir.resolve("../VERSION").readText().trim()
val handshakeAbi = providers.gradleProperty("dalConsumerHandshakeAbi").orNull

val extraModels = providers.gradleProperty("dalConsumerExtraModels").orNull
val forcedEmoVersion = providers.gradleProperty("dalConsumerForcedModelVersion").orNull
if (forcedEmoVersion != null) {
    configurations.configureEach {
        resolutionStrategy.force("ai.desertant:emo:$forcedEmoVersion")
    }
}

android {
    namespace = "ai.desertant.consumer.handshake"
    compileSdk = 37

    defaultConfig {
        applicationId = "ai.desertant.consumer.handshake"
        minSdk = 24
        targetSdk = 37
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        if (handshakeAbi != null && handshakeAbi != "all") ndk.abiFilters.add(handshakeAbi)
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    implementation(platform("ai.desertant:bom:$sdkVersion"))
    implementation("ai.desertant:emo")
    implementation("ai.desertant:core")
    extraModels?.split(',')?.forEach { implementation("ai.desertant:$it") }
    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.junit)
}
