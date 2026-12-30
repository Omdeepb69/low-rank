import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
    id("com.chaquo.python")
}

// The key is private to whoever builds the app. Without it, release builds fall back to the debug key.
val signing = Properties().apply { rootProject.file("signing/signing.properties").takeIf { it.exists() }?.let { f -> f.inputStream().use { load(it) } } }

android {
    namespace = "com.lowrank.app"
    compileSdk = 36
    defaultConfig {
        applicationId = "com.lowrank.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 4
        versionName = "1.3.0"
        testInstrumentationRunner = "com.lowrank.app.OnDevice"
    }
    flavorDimensions += "abi"
    productFlavors {
        create("phone") { dimension = "abi"; ndk { abiFilters += "arm64-v8a" } }
        create("emu") { dimension = "abi"; ndk { abiFilters += "x86_64" } }
    }
    signingConfigs {
        if (signing.isNotEmpty()) create("own") {
            storeFile = rootProject.file(signing.getProperty("store")); storePassword = signing.getProperty("password")
            keyAlias = signing.getProperty("alias"); keyPassword = signing.getProperty("password")
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("own") ?: signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures { compose = true }
    // `./gradlew :app:lintEmuDebug` finds calls that older Android versions do not have. The compiler does not:
    // list.removeLast(), for example, compiles and then crashes on everything before Android 15.
    lint { checkReleaseBuilds = false; checkOnly += listOf("NewApi", "InlinedApi", "WrongConstant"); error += "NewApi"; checkDependencies = false }
    testOptions { unitTests { isIncludeAndroidResources = true; isReturnDefaultValues = true
        all {
            it.maxHeapSize = "1400m"; it.testLogging { events("failed"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
            it.systemProperty("robolectric.graphicsMode", "NATIVE"); it.systemProperty("root", rootProject.projectDir.absolutePath)
            it.systemProperty("shots", System.getenv("SHOTS") ?: rootProject.file("build/shots").absolutePath); it.systemProperty("only", System.getenv("ONLY") ?: "")
            it.outputs.upToDateWhen { false }
        } } }
}
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

chaquopy {
    defaultConfig {
        version = "3.8"
        buildPython(rootProject.file("tools/.venv38/bin/python").absolutePath)
        pip {
            // The C++ runtime PyTorch was built with. Newer ones carry a different stack unwinder, and then every
            // PyTorch error, even a simple shape mismatch, kills the process instead of raising an exception.
            install("chaquopy-libcxx==10000")
            install("numpy==1.19.5")
            install("torch==1.8.1")
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.core:core-ktx:1.17.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    implementation("ru.noties:jlatexmath-android:0.2.0")
    implementation("ru.noties:jlatexmath-android-font-greek:0.2.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.16")
    testImplementation(platform("androidx.compose:compose-bom:2025.10.01"))
    testImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}
