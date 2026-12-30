# Called from Python by name.
-keep class com.lowrank.app.lab.** { *; }
# The formula library finds its commands and fonts by reflection.
-keep class org.scilab.forge.jlatexmath.** { *; }
-keep class ru.noties.jlatexmath.** { *; }
-dontwarn java.awt.**
-dontwarn javax.**
# Readable stack traces.
-keepattributes SourceFile,LineNumberTable
