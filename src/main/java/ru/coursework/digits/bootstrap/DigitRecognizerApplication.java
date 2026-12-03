package ru.coursework.digits.bootstrap;

import javafx.application.Application;
import javafx.scene.Scene;
import javafx.stage.Stage;

public final class DigitRecognizerApplication extends Application {
    @Override
    public void start(Stage stage) {
        AppCompositionRoot root = new AppCompositionRoot();
        Scene scene = new Scene(root.createView(), 1280, 790);
        scene.getStylesheets().add(getClass().getResource("/styles/application.css").toExternalForm());
        stage.setTitle("Распознавание рукописных цифр 2.0 — Шафеев А. Р.");
        stage.setMinWidth(1080);
        stage.setMinHeight(700);
        stage.setScene(scene);
        stage.show();
    }

    public static void main(String[] args) {
        launch(args);
    }
}
