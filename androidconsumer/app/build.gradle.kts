// An Android app depending on every SDK, with the README's install lines and
// nothing else: core is not listed, because apps get it through a model.
// Kotlin is AGP's built-in Kotlin, at the version the root build loads.
plugins {
    id("com.android.application")
}

val sdkVersion = rootDir.resolve("../VERSION").readText().trim()
val handshakeAbi = providers.gradleProperty("dalConsumerHandshakeAbi").orNull

android {
    namespace = "ai.desertant.consumer"
    compileSdk = 37

    defaultConfig {
        applicationId = "ai.desertant.consumer"
        // The README's floor. Manifest merging fails if any AAR asks for more.
        minSdk = 24
        targetSdk = 37
        // The on-device run installs one ABI's natives, not all of them.
        if (handshakeAbi != null && handshakeAbi != "all") ndk.abiFilters.add(handshakeAbi)
    }

    buildTypes {
        // What a customer ships: R8 in full mode (AGP 9's default) and resource
        // shrinking, with the SDKs' own consumer rules and nothing of ours.
        // proguard-fixture.pro keeps only this fixture's callers, so everything
        // the SDKs retain is what their rules and reachability keep. The default
        // proguard-android-optimize.txt is left out on purpose: it carries its
        // own `native <methods>` rule, which would hide a gap in the SDKs'.
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles("proguard-fixture.pro")
            // The fixture is never published; the debug key lets the
            // on-device smoke run install the minified APK.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    lint {
        abortOnError = true
        checkAllWarnings = true
        checkTestSources = true
        warningsAsErrors = true
        error += "AutoboxingStateCreation"
        // Dependency updates are handled independently of lint.
        disable += setOf("GradleDependency", "NewerVersionAvailable", "AndroidGradlePluginVersion")
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        freeCompilerArgs.add("-Xwarning-level=DEPRECATION:error")
    }
}

// Every SDK, as check:android-consumer lists them (dal_models_with kotlin), so
// a new model is covered without editing this file. The check also requires a
// source file for it.
val models = providers.gradleProperty("dalConsumerModels").orNull
    ?: error("pass -PdalConsumerModels=<model,...>, or run `mise run check:android-consumer`")
val mixedVersion = providers.gradleProperty("dalConsumerMixedVersion").orNull

dependencies {
    lintChecks(libs.androidx.compose.runtime.lint)

    if (mixedVersion == null) implementation(platform("ai.desertant:bom:$sdkVersion"))
    models.split(',').filter { it.isNotEmpty() }
        .forEach { model ->
            implementation(when {
                mixedVersion == null -> "ai.desertant:$model"
                model == "emo" -> "ai.desertant:$model:$mixedVersion"
                else -> "ai.desertant:$model:$sdkVersion"
            })
        }
}
