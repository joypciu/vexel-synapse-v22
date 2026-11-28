plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.vexel.synapse"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.vexel.synapse"
        minSdk = 31
        targetSdk = 35
        versionCode = 22
        versionName = "22.0.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.webkit:webkit:1.12.1")
    // Google LiteRT-LM on-device inference SDK (CPU / GPU / NPU)
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.0")
}
