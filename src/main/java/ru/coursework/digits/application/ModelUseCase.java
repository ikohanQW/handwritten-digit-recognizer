package ru.coursework.digits.application;

import ru.coursework.digits.domain.port.ModelStorePort;
import ru.coursework.digits.domain.port.NeuralNetworkPort;
import ru.coursework.digits.domain.model.NeuralNetworkState;
import ru.coursework.digits.domain.model.DigitSample;
import java.util.List;

import java.io.IOException;
import java.nio.file.Path;

public final class ModelUseCase {
    private final NeuralNetworkPort network;
    private final ModelStorePort store;
    private final NeuralNetworkState initialState;
    private final List<DigitSample> qualitySamples;

    public ModelUseCase(NeuralNetworkPort network, ModelStorePort store) {
        this(network, store, List.of());
    }

    public ModelUseCase(NeuralNetworkPort network, ModelStorePort store, List<DigitSample> qualitySamples) {
        this.network = network;
        this.store = store;
        this.initialState = network.snapshot();
        this.qualitySamples = List.copyOf(qualitySamples);
    }

    public void save(Path path) throws IOException {
        store.save(path, network.snapshot());
    }

    public void load(Path path) throws IOException {
        var candidate = store.load(path);
        var before = network.snapshot();

        try {
            network.restore(candidate);
            int[] counts = new int[10];
            int[] correct = new int[10];

            for (DigitSample sample : qualitySamples) {
                counts[sample.label()]++;

                if (network.predict(sample.pixels()).digit() == sample.label()) {
                    correct[sample.label()]++;
                }
            }

            for (int digit = 0; digit < 10; digit++) {
                if (counts[digit] > 0 && correct[digit] < counts[digit] * 0.80) {
                    throw new IOException("Модель плохо распознаёт цифру " + digit
                            + ". Текущая модель сохранена; используйте встроенную модель.");
                }
            }
        } catch (IOException | RuntimeException exception) {
            network.restore(before);
            throw exception;
        }
    }

    public void reset() {
        network.restore(initialState);
    }
}
