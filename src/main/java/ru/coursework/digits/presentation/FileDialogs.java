package ru.coursework.digits.presentation;

import javafx.stage.DirectoryChooser;
import javafx.stage.FileChooser;
import javafx.stage.Window;
import java.io.File;
import java.nio.file.Path;
import java.util.Optional;

final class FileDialogs {
    private FileDialogs() {}

    static Optional<Path> openImage(Window owner) {
        FileChooser chooser = new FileChooser();
        chooser.setTitle("Выберите изображение цифры");
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter(
                "Изображения", "*.png", "*.jpg", "*.jpeg", "*.bmp"));
        return path(chooser.showOpenDialog(owner));
    }

    static Optional<Path> chooseDataset(Window owner) {
        DirectoryChooser chooser = new DirectoryChooser();
        chooser.setTitle("Папка с файлами MNIST");
        return path(chooser.showDialog(owner));
    }

    static Optional<Path> saveModel(Window owner) {
        FileChooser chooser = modelChooser("Сохранить модель");
        chooser.setInitialFileName("digit-model.dnet");
        return path(chooser.showSaveDialog(owner));
    }

    static Optional<Path> loadModel(Window owner) {
        return path(modelChooser("Загрузить модель").showOpenDialog(owner));
    }

    private static Optional<Path> path(File file) {
        return Optional.ofNullable(file).map(File::toPath);
    }

    private static FileChooser modelChooser(String title) {
        FileChooser chooser = new FileChooser();
        chooser.setTitle(title);
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("Модель Digit Recognizer", "*.dnet", "*.bin"));

        return chooser;
    }
}
