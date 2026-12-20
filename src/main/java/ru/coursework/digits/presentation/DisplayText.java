package ru.coursework.digits.presentation;

import java.nio.file.Path;

final class DisplayText {
    private DisplayText() {}

    static String confidence(double value) {
        return String.format("Уверенность %.1f %%", value * 100);
    }

    static String accuracy(double value) {
        return String.format("%.2f %%", value * 100);
    }

    static String datasetPath(Path path) {
        return "Папка: " + path.toAbsolutePath();
    }
}
