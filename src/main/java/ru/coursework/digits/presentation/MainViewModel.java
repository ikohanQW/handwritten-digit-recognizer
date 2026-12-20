package ru.coursework.digits.presentation;

import javafx.application.Platform;
import ru.coursework.digits.infrastructure.image.ImageFileReader;
import javafx.beans.property.BooleanProperty;
import javafx.beans.property.DoubleProperty;
import javafx.beans.property.ObjectProperty;
import javafx.beans.property.SimpleBooleanProperty;
import javafx.beans.property.SimpleDoubleProperty;
import javafx.beans.property.SimpleObjectProperty;
import javafx.beans.property.SimpleStringProperty;
import javafx.beans.property.StringProperty;
import javafx.concurrent.Task;
import javafx.embed.swing.SwingFXUtils;
import javafx.scene.image.Image;
import ru.coursework.digits.application.FineTuneUseCase;
import ru.coursework.digits.application.ModelUseCase;
import ru.coursework.digits.application.RecognitionUseCase;
import ru.coursework.digits.application.TrainingRequest;
import ru.coursework.digits.application.TrainingUseCase;
import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.NetworkInspection;
import ru.coursework.digits.domain.model.Prediction;
import ru.coursework.digits.domain.model.TrainingProgress;
import ru.coursework.digits.domain.model.TrainingSummary;
import ru.coursework.digits.domain.port.ImagePreprocessorPort;
import ru.coursework.digits.infrastructure.mnist.MnistExampleSource;
import ru.coursework.digits.infrastructure.mnist.MnistDatasetBundle;
import ru.coursework.digits.infrastructure.mnist.MnistDownloader;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.function.Consumer;

public final class MainViewModel {
    private final RecognitionUseCase recognition;
    private final TrainingUseCase training;
    private final FineTuneUseCase fineTune;
    private final ModelUseCase models;
    private final MnistDownloader downloader;
    private final ImagePreprocessorPort preprocessor;
    private final StringProperty status = new SimpleStringProperty();
    private final StringProperty predictedDigit = new SimpleStringProperty("—");
    private final DoubleProperty confidence = new SimpleDoubleProperty(0.0);
    private final DoubleProperty progress = new SimpleDoubleProperty(0.0);
    private final BooleanProperty busy = new SimpleBooleanProperty(false);
    private final ObjectProperty<Prediction> prediction = new SimpleObjectProperty<>();
    private final ObjectProperty<NetworkInspection> inspection = new SimpleObjectProperty<>();
    private final ObjectProperty<Image> normalizedPreview = new SimpleObjectProperty<>();
    private volatile Task<?> activeTask;
    private double[] lastPixels;
    private BufferedImage lastImage;
    private final MnistExampleSource examples = new MnistExampleSource();

    public MainViewModel(
            RecognitionUseCase recognition,
            TrainingUseCase training,
            FineTuneUseCase fineTune,
            ModelUseCase models,
            MnistDownloader downloader,
            ImagePreprocessorPort preprocessor,
            boolean pretrained
    ) {
        this.recognition = recognition;
        this.training = training;
        this.fineTune = fineTune;
        this.models = models;
        this.downloader = downloader;
        this.preprocessor = preprocessor;
        status.set(pretrained
                ? "Предобученная модель загружена. Нарисуйте цифру или откройте изображение."
                : "Модель инициализирована случайно. Загрузите MNIST и выполните обучение.");
    }

    void openImage(Path path, Consumer<BufferedImage> displayImage) {
        runTask("Загрузка изображения…", new Task<BufferedImage>() {
            @Override
            protected BufferedImage call() throws java.io.IOException {
                return ImageFileReader.read(path);
            }
        }, image -> {
            displayImage.accept(image);
            status.set("Изображение загружено: " + path.getFileName());
        });
    }

    public void recognize(BufferedImage image) {
        if (!ensureIdle()) {
            return;
        }

        resetRecognition();

        try {
            RecognitionUseCase.RecognitionResult result = recognition.execute(image);
            prediction.set(result.prediction());
            inspection.set(result.inspection());
            predictedDigit.set(Integer.toString(result.prediction().digit()));
            confidence.set(result.prediction().confidence());
            normalizedPreview.set(SwingFXUtils.toFXImage(result.preview(), null));
            lastPixels = result.normalizedPixels();
            lastImage = image;
            status.set("Распознавание выполнено. Проверьте вероятности и визуализацию слоёв.");
        } catch (RuntimeException exception) {
            status.set("Ошибка: " + exception.getMessage());
        }
    }

    public void resetRecognition() {
        lastPixels = null;
        lastImage = null;
        prediction.set(null);
        inspection.set(null);
        predictedDigit.set("—");
        confidence.set(0.0);
        normalizedPreview.set(null);
    }

    public void downloadDataset(Path directory) {
        runTask("Загрузка MNIST…", new Task<>() {
            @Override
            protected Void call() throws Exception {
                downloader.download(directory, item -> postProgress(this, () -> {
                    progress.set(item.fraction());
                    status.set("Загружено " + item.completedFiles() + " из " + item.totalFiles()
                            + ": " + item.fileName());
                }));

                return null;
            }
        }, ignored -> {
            progress.set(1.0);
            status.set("MNIST загружен в " + directory.toAbsolutePath());
        });
    }

    public void train(Path directory, TrainingRequest request, Consumer<TrainingProgress> progressConsumer) {
        if (!ensureIdle()) {
            return;
        }

        resetRecognition();

        runTask("Чтение MNIST и подготовка обучения…", new Task<TrainingSummary>() {
            @Override
            protected TrainingSummary call() throws Exception {
                MnistDatasetBundle bundle = MnistDatasetBundle.load(directory);

                return training.execute(bundle.training(), bundle.validation(), request, item ->
                        postProgress(this, () -> {
                            progress.set(item.epoch() / (double) item.totalEpochs());
                            status.set("Эпоха " + item.epoch() + "/" + item.totalEpochs()
                                    + ", точность: " + DisplayText.accuracy(item.validationAccuracy()));
                            progressConsumer.accept(item);
                        }), this::isCancelled);
            }
        }, summary -> {
            progress.set(summary.cancelled() ? 0.0 : 1.0);
            status.set(summary.cancelled() ? "Обучение отменено; исходная модель восстановлена"
                    : summary.selectedEpoch() == 0
                    ? "Обучение завершено. Сохранена исходная модель: новые эпохи не улучшили проверку всех цифр."
                    : "Сохранена лучшая эпоха " + summary.selectedEpoch() + ", точность: "
                    + DisplayText.accuracy(summary.finalAccuracy()));
        });
    }

    public void loadRandomDatasetSample(Path directory, Consumer<BufferedImage> imageConsumer) {
        runTask("Загрузка примера MNIST…", new Task<MnistExampleSource.Example>() {
            @Override
            protected MnistExampleSource.Example call() throws Exception {
                return examples.next(directory);
            }
        }, example -> {
            DigitSample sample = example.sample();
            BufferedImage image = preprocessor.createPreview(sample.pixels(), 10);
            imageConsumer.accept(image);
            recognize(image);
            status.set(example.source() + ", правильная метка: " + sample.label()
                    + "; ответ модели: " + predictedDigit.get());
        });
    }

    public void fineTune(int correctLabel) {
        if (!ensureIdle()) {
            return;
        }

        if (lastPixels == null) {
            status.set("Сначала распознайте изображение, затем укажите правильную цифру");
            return;
        }
        double[] pixels = lastPixels.clone();
        BufferedImage image = lastImage;
        runTask("Дообучение с проверкой остальных цифр…", new Task<FineTuneUseCase.Result>() {
            @Override
            protected FineTuneUseCase.Result call() {
                return fineTune.execute(pixels, correctLabel);
            }
        }, result -> {
            recognize(image);
            status.set(result.message() + ". Ответ модели: " + predictedDigit.get());
        });
    }

    public void saveModel(Path path) {
        if (!ensureIdle()) {
            return;
        }

        try {
            models.save(path);
            status.set("Модель сохранена: " + path.toAbsolutePath());
        } catch (Exception exception) {
            status.set("Не удалось сохранить модель: " + exception.getMessage());
        }
    }

    public void loadModel(Path path) {
        if (!ensureIdle()) {
            return;
        }

        try {
            models.load(path);
            resetRecognition();
            status.set("Модель загружена: " + path.toAbsolutePath());
        } catch (Exception exception) {
            status.set("Не удалось загрузить модель: " + exception.getMessage());
        }
    }

    public void cancel() {
        Task<?> task = activeTask;

        if (task != null) {
            task.cancel();
        }
    }

    public void resetModel() {
        if (!ensureIdle()) {
            return;
        }

        models.reset();
        resetRecognition();
        status.set("Встроенная модель восстановлена. Изменения весов сброшены.");
    }

    private boolean ensureIdle() {
        if (busy.get()) {
            status.set("Дождитесь завершения текущей операции или отмените её");

            return false;
        }

        return true;
    }

    private void postProgress(Task<?> task, Runnable update) {
        Platform.runLater(() -> {
            if (activeTask == task && !task.isCancelled()) {
                update.run();
            }
        });
    }

    private <T> void runTask(String initialStatus, Task<T> task, Consumer<T> success) {
        if (!ensureIdle()) {
            return;
        }
        busy.set(true);
        progress.set(0.0);
        status.set(initialStatus);
        activeTask = task;
        task.setOnCancelled(event -> status.set("Ожидание завершения отменённой операции…"));
        Thread thread = new Thread(() -> {
            try {
                task.run();
            } finally {
                Platform.runLater(() -> finishTask(task, success));
            }
        }, "digit-recognizer-worker");
        thread.setDaemon(true);
        thread.start();
    }

    private <T> void finishTask(Task<T> task, Consumer<T> success) {
        if (activeTask != task) {
            return;
        }

        activeTask = null;
        busy.set(false);

        if (task.isCancelled()) {
            progress.set(0.0);
            status.set("Операция отменена");
        } else if (task.getException() != null) {
            status.set("Ошибка: " + task.getException().getMessage());
        } else {
            try {
                success.accept(task.getValue());
            } catch (RuntimeException exception) {
                status.set("Ошибка: " + exception.getMessage());
            }
        }
    }

    public StringProperty statusProperty() {
        return status;
    }

    public StringProperty predictedDigitProperty() {
        return predictedDigit;
    }

    public DoubleProperty confidenceProperty() {
        return confidence;
    }

    public DoubleProperty progressProperty() {
        return progress;
    }

    public BooleanProperty busyProperty() {
        return busy;
    }

    public ObjectProperty<Prediction> predictionProperty() {
        return prediction;
    }

    public ObjectProperty<NetworkInspection> inspectionProperty() {
        return inspection;
    }

    public ObjectProperty<Image> normalizedPreviewProperty() {
        return normalizedPreview;
    }
}
