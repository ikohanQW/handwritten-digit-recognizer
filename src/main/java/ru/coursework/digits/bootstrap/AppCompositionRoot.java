package ru.coursework.digits.bootstrap;

import ru.coursework.digits.application.FineTuneUseCase;
import ru.coursework.digits.application.ModelUseCase;
import ru.coursework.digits.application.RecognitionUseCase;
import ru.coursework.digits.application.TrainingUseCase;
import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.infrastructure.image.StandardImagePreprocessor;
import ru.coursework.digits.infrastructure.ml.DenseNeuralNetwork;
import ru.coursework.digits.infrastructure.mnist.MnistDownloader;
import ru.coursework.digits.infrastructure.model.BinaryModelStore;
import ru.coursework.digits.infrastructure.model.ReplaySampleStore;
import ru.coursework.digits.presentation.MainView;
import ru.coursework.digits.presentation.MainViewModel;

import java.io.IOException;
import java.io.InputStream;

public final class AppCompositionRoot {
    private static final int HIDDEN_NEURONS = 128;

    public MainView createView() {
        DenseNeuralNetwork network = new DenseNeuralNetwork(DigitSample.PIXEL_COUNT, HIDDEN_NEURONS, 56L);
        StandardImagePreprocessor preprocessor = new StandardImagePreprocessor();
        BinaryModelStore modelStore = new BinaryModelStore();
        boolean pretrained = loadBundledModel(network, modelStore);
        var referenceSamples = new ReplaySampleStore().loadBundled();

        MainViewModel viewModel = new MainViewModel(
                new RecognitionUseCase(preprocessor, network),
                new TrainingUseCase(network),
                new FineTuneUseCase(network, referenceSamples),
                new ModelUseCase(network, modelStore, referenceSamples),
                new MnistDownloader(),
                preprocessor,
                pretrained
        );

        return new MainView(viewModel);
    }

    private boolean loadBundledModel(DenseNeuralNetwork network, BinaryModelStore store) {
        try (InputStream input = getClass().getResourceAsStream("/model/mnist-mlp.bin")) {
            if (input == null) {
                throw new IllegalStateException("Встроенная модель отсутствует. Распакуйте проект полностью.");
            }
            network.restore(store.read(input));

            return true;
        } catch (IOException | IllegalArgumentException exception) {
            throw new IllegalStateException("Не удалось загрузить встроенную модель. Пересоберите проект через Maven.", exception);
        }
    }
}
