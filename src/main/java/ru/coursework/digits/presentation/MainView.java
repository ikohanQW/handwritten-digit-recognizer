package ru.coursework.digits.presentation;

import javafx.beans.binding.Bindings;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Parent;
import javafx.scene.chart.LineChart;
import javafx.scene.chart.NumberAxis;
import javafx.scene.chart.XYChart;
import javafx.scene.control.Button;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.Spinner;
import javafx.scene.control.Tab;
import javafx.scene.control.TabPane;
import javafx.scene.control.TextField;
import javafx.scene.image.ImageView;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.FlowPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;
import javafx.stage.DirectoryChooser;
import javafx.stage.FileChooser;
import javafx.stage.Window;
import ru.coursework.digits.application.TrainingRequest;
import ru.coursework.digits.presentation.component.DigitCanvas;
import ru.coursework.digits.presentation.component.LayerVisualizationPane;
import ru.coursework.digits.presentation.component.ProbabilityPane;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Path;

public final class MainView extends BorderPane {
    private final MainViewModel viewModel;
    private final DigitCanvas digitCanvas = new DigitCanvas(330);
    private final Label datasetLabel = new Label();
    private final XYChart.Series<Number, Number> accuracySeries = new XYChart.Series<>();

    private Path datasetPath = Path.of("data", "mnist");

    public MainView(MainViewModel viewModel) {
        this.viewModel = viewModel;
        digitCanvas.setOnContentChanged(viewModel::resetRecognition);
        digitCanvas.disableProperty().bind(viewModel.busyProperty());
        getStyleClass().add("app-root");
        setTop(createHeader());
        setCenter(createWorkspace());
        setBottom(createStatusBar());
    }

    private Parent createHeader() {
        Label title = new Label("Распознавание рукописных цифр");
        title.getStyleClass().add("app-title");

        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);

        Label author = new Label("Шафеев Альберт Русланович");
        author.getStyleClass().add("author-chip");

        HBox header = new HBox(16, title, spacer, author);
        header.setAlignment(Pos.CENTER_LEFT);
        header.setPadding(new Insets(18, 24, 14, 24));
        header.getStyleClass().add("header");

        return header;
    }

    private Parent createWorkspace() {
        VBox drawingCard = createDrawingCard();

        VBox resultCard = createResultCard();

        TabPane tabs = createTabs();
        tabs.setPrefWidth(470);
        HBox.setHgrow(tabs, Priority.ALWAYS);

        HBox workspace = new HBox(16, drawingCard, resultCard, tabs);
        workspace.setPadding(new Insets(18, 22, 18, 22));
        workspace.setAlignment(Pos.TOP_LEFT);

        ScrollPane scroll = new ScrollPane(workspace);
        scroll.setFitToHeight(true);
        scroll.setFitToWidth(true);
        scroll.getStyleClass().add("workspace-scroll");

        return scroll;
    }

    private VBox createDrawingCard() {
        Label title = sectionTitle("1. Изображение цифры");

        Label hint = new Label("Нарисуйте цифру мышью или загрузите PNG/JPG.");
        hint.getStyleClass().add("muted");
        hint.setWrapText(true);

        Button recognize = primaryButton("Распознать");
        recognize.disableProperty().bind(viewModel.busyProperty());
        recognize.setOnAction(event -> viewModel.recognize(digitCanvas.snapshotImage()));

        Button clear = new Button("Очистить");
        clear.disableProperty().bind(viewModel.busyProperty());
        clear.setOnAction(event -> {
            digitCanvas.clear();
            viewModel.statusProperty().set("Поле очищено. Нарисуйте новую цифру.");
        });

        Button open = new Button("Открыть файл");
        open.disableProperty().bind(viewModel.busyProperty());
        open.setOnAction(event -> openImage());

        Button datasetSample = new Button("Пример MNIST");
        datasetSample.disableProperty().bind(viewModel.busyProperty());
        datasetSample.setOnAction(event -> viewModel.loadRandomDatasetSample(datasetPath, digitCanvas::showImage));

        FlowPane buttons = new FlowPane(8, 8, recognize, clear, open, datasetSample);

        VBox card = new VBox(10, title, hint, digitCanvas, buttons);
        card.getStyleClass().add("card");
        card.setPrefWidth(365);

        return card;
    }

    private VBox createResultCard() {
        Label title = sectionTitle("2. Результат");

        Label digit = new Label();
        digit.textProperty().bind(viewModel.predictedDigitProperty());
        digit.getStyleClass().add("predicted-digit");

        Label confidence = new Label();
        confidence.textProperty().bind(Bindings.createStringBinding(
                () -> String.format("Уверенность %.1f %%", viewModel.confidenceProperty().get() * 100),
                viewModel.confidenceProperty()));
        confidence.getStyleClass().add("confidence");

        ImageView preview = new ImageView();
        preview.setFitWidth(112);
        preview.setFitHeight(112);
        preview.setPreserveRatio(true);
        preview.imageProperty().bind(viewModel.normalizedPreviewProperty());
        preview.getStyleClass().add("preview");

        ProbabilityPane probabilities = new ProbabilityPane();
        probabilities.setPrefWidth(250);
        viewModel.predictionProperty().addListener((observable, oldValue, newValue) -> probabilities.update(newValue));

        ComboBox<Integer> correctLabel = new ComboBox<>();

        for (int digitValue = 0; digitValue < 10; digitValue++) {
            correctLabel.getItems().add(digitValue);
        }
        correctLabel.setPromptText("Правильная цифра");
        correctLabel.setMaxWidth(Double.MAX_VALUE);
        correctLabel.setId("correctLabel");
        viewModel.predictionProperty().addListener((observable, oldValue, newValue) -> {
            if (newValue == null) {
                correctLabel.setValue(null);
            }
        });

        Button fineTune = new Button("Дообучить");
        fineTune.setMaxWidth(Double.MAX_VALUE);
        fineTune.disableProperty().bind(viewModel.busyProperty()
                .or(correctLabel.valueProperty().isNull())
                .or(viewModel.predictionProperty().isNull()));
        fineTune.setOnAction(event -> viewModel.fineTune(correctLabel.getValue()));

        VBox correction = new VBox(8, correctLabel, fineTune);
        correction.setAlignment(Pos.CENTER);

        VBox card = new VBox(9, title, digit, confidence, preview, probabilities, correction);
        card.setAlignment(Pos.TOP_CENTER);
        card.getStyleClass().add("card");
        card.setPrefWidth(285);

        return card;
    }

    private TabPane createTabs() {
        TabPane tabs = new TabPane();
        tabs.setTabClosingPolicy(TabPane.TabClosingPolicy.UNAVAILABLE);

        Tab training = new Tab("Обучение", createTrainingPane());
        LayerVisualizationPane layers = new LayerVisualizationPane();
        viewModel.inspectionProperty().addListener((observable, oldValue, newValue) -> layers.update(newValue));

        Tab visualization = new Tab("Визуализация слоёв", layers);
        tabs.getTabs().addAll(training, visualization);

        return tabs;
    }

    private Parent createTrainingPane() {
        datasetLabel.setText("Папка: " + datasetPath.toAbsolutePath());
        datasetLabel.getStyleClass().add("muted");
        datasetLabel.setWrapText(true);

        Button chooseFolder = new Button("Выбрать папку");
        chooseFolder.disableProperty().bind(viewModel.busyProperty());
        chooseFolder.setOnAction(event -> chooseDatasetDirectory());

        Button download = new Button("Скачать MNIST");
        download.disableProperty().bind(viewModel.busyProperty());
        download.setOnAction(event -> viewModel.downloadDataset(datasetPath));

        HBox dataButtons = new HBox(8, chooseFolder, download);

        Spinner<Integer> epochs = new Spinner<>(1, 20, 3);
        epochs.setEditable(true);

        Spinner<Integer> samples = new Spinner<>(1_000, 60_000, 10_000, 1_000);
        samples.setEditable(true);

        Spinner<Integer> validation = new Spinner<>(500, 10_000, 2_000, 500);
        validation.setEditable(true);

        Spinner<Integer> batch = new Spinner<>(1, 256, 32, 1);
        batch.setEditable(true);
        TextField rate = new TextField("0.003");

        VBox form = new VBox(7,
                field("Эпохи", epochs),
                field("Обучающих примеров", samples),
                field("Проверочных примеров", validation),
                field("Размер мини-пакета", batch),
                field("Скорость обучения", rate));
        form.disableProperty().bind(viewModel.busyProperty());

        NumberAxis xAxis = new NumberAxis();
        xAxis.setLabel("Эпоха");
        xAxis.setForceZeroInRange(false);

        NumberAxis yAxis = new NumberAxis(0, 100, 10);
        yAxis.setLabel("Точность, %");

        LineChart<Number, Number> chart = new LineChart<>(xAxis, yAxis);
        chart.setLegendVisible(false);
        chart.setAnimated(false);
        chart.setCreateSymbols(true);
        chart.setPrefHeight(245);
        accuracySeries.setName("Валидационная точность");
        chart.getData().add(accuracySeries);

        Button train = primaryButton("Начать обучение");
        train.disableProperty().bind(viewModel.busyProperty());
        train.setOnAction(event -> {
            try {
                epochs.commitValue();
                samples.commitValue();
                validation.commitValue();
                batch.commitValue();

                TrainingRequest request = new TrainingRequest(
                        epochs.getValue(), batch.getValue(), Double.parseDouble(rate.getText().replace(',', '.')),
                        samples.getValue(), validation.getValue());
                accuracySeries.getData().clear();
                viewModel.train(datasetPath, request, item -> accuracySeries.getData().add(
                        new XYChart.Data<>(item.epoch(), item.validationAccuracy() * 100)));
            } catch (RuntimeException exception) {
                viewModel.statusProperty().set("Некорректные параметры: " + exception.getMessage());
            }
        });

        Button cancel = new Button("Отменить");
        cancel.disableProperty().bind(viewModel.busyProperty().not());
        cancel.setOnAction(event -> viewModel.cancel());

        Button save = new Button("Сохранить модель");
        save.disableProperty().bind(viewModel.busyProperty());
        save.setOnAction(event -> saveModel());

        Button load = new Button("Загрузить модель");
        load.disableProperty().bind(viewModel.busyProperty());
        load.setOnAction(event -> loadModel());

        Button resetModel = new Button("Восстановить встроенную модель");
        resetModel.disableProperty().bind(viewModel.busyProperty());
        resetModel.setOnAction(event -> viewModel.resetModel());

        FlowPane actions = new FlowPane(8, 8, train, cancel, save, load, resetModel);

        VBox content = new VBox(11, sectionTitle("Данные MNIST"), datasetLabel, dataButtons,
                sectionTitle("Параметры нейросети"), form, actions, chart);
        content.setPadding(new Insets(14));

        return content;
    }

    private Parent createStatusBar() {
        Label status = new Label();
        status.textProperty().bind(viewModel.statusProperty());
        status.setMaxWidth(Double.MAX_VALUE);
        HBox.setHgrow(status, Priority.ALWAYS);

        ProgressBar progress = new ProgressBar();
        progress.progressProperty().bind(viewModel.progressProperty());
        progress.setPrefWidth(210);
        progress.visibleProperty().bind(viewModel.busyProperty());
        progress.managedProperty().bind(progress.visibleProperty());

        HBox bar = new HBox(12, status, progress);
        bar.setAlignment(Pos.CENTER_LEFT);
        bar.setPadding(new Insets(10, 22, 12, 22));
        bar.getStyleClass().add("status-bar");

        return bar;
    }

    private HBox field(String labelText, javafx.scene.Node control) {
        Label label = new Label(labelText);
        label.setMinWidth(175);

        HBox row = new HBox(8, label, control);
        row.setAlignment(Pos.CENTER_LEFT);

        return row;
    }

    private Label sectionTitle(String text) {
        Label label = new Label(text);
        label.getStyleClass().add("section-title");

        return label;
    }

    private Button primaryButton(String text) {
        Button button = new Button(text);
        button.getStyleClass().add("primary-button");

        return button;
    }

    private Window window() {
        return getScene() == null ? null : getScene().getWindow();
    }

    private void openImage() {
        FileChooser chooser = new FileChooser();
        chooser.setTitle("Выберите изображение цифры");
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter(
                "Изображения", "*.png", "*.jpg", "*.jpeg", "*.bmp"
        ));
        File file = chooser.showOpenDialog(window());

        if (file == null) {
            return;
        }

        try {
            BufferedImage image = ImageIO.read(file);

            if (image == null) {
                throw new IOException("формат не поддерживается");
            }
            digitCanvas.showImage(image);
            viewModel.statusProperty().set("Изображение загружено: " + file.getName());
        } catch (IOException exception) {
            viewModel.statusProperty().set("Не удалось открыть изображение: " + exception.getMessage());
        }
    }

    private void chooseDatasetDirectory() {
        DirectoryChooser chooser = new DirectoryChooser();
        chooser.setTitle("Папка с файлами MNIST");
        File selected = chooser.showDialog(window());

        if (selected != null) {
            datasetPath = selected.toPath();
            datasetLabel.setText("Папка: " + datasetPath.toAbsolutePath());
        }
    }

    private void saveModel() {
        FileChooser chooser = modelChooser("Сохранить модель");
        chooser.setInitialFileName("digit-model.dnet");
        File selected = chooser.showSaveDialog(window());

        if (selected != null) {
            viewModel.saveModel(selected.toPath());
        }
    }

    private void loadModel() {
        FileChooser chooser = modelChooser("Загрузить модель");
        File selected = chooser.showOpenDialog(window());

        if (selected != null) {
            viewModel.loadModel(selected.toPath());
        }
    }

    private FileChooser modelChooser(String title) {
        FileChooser chooser = new FileChooser();
        chooser.setTitle(title);
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("Модель Digit Recognizer", "*.dnet", "*.bin"));

        return chooser;
    }
}
