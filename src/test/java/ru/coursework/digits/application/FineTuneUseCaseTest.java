package ru.coursework.digits.application;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.infrastructure.ml.DenseNeuralNetwork;
import ru.coursework.digits.infrastructure.model.BinaryModelStore;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FineTuneUseCaseTest {
    @Test
    void updatesWeightsAndKeepsTheNewPredictionAfterSaving(@TempDir Path directory) throws Exception {
        var network = new DenseNeuralNetwork(DigitSample.PIXEL_COUNT, 8, 56L);
        double[] pixels = initiallyMisclassifiedAsNonzero(network);
        var before = network.snapshot();

        var result = new FineTuneUseCase(network, blankReferenceSamples()).execute(pixels, 0);

        assertTrue(result.applied(), result.message());
        var updated = network.snapshot();
        assertFalse(Arrays.equals(before.outputWeights(), updated.outputWeights()));
        assertTrue(updated.personalExamples().isEmpty());
        var prediction = network.predict(pixels);
        assertEquals(0, prediction.digit());

        var store = new BinaryModelStore();
        Path output = directory.resolve("trained.dnet");
        store.save(output, updated);
        var reloaded = new DenseNeuralNetwork(DigitSample.PIXEL_COUNT, 8, 0L);
        reloaded.restore(store.load(output));
        assertArrayEquals(prediction.probabilities(), reloaded.predict(pixels).probabilities());
    }

    @Test
    void restoresAllParametersIfAClassRegresses() {
        var network = new DenseNeuralNetwork(DigitSample.PIXEL_COUNT, 8, 56L);
        double[] pixels = initiallyMisclassifiedAsNonzero(network);
        int oldLabel = network.predict(pixels).digit();
        List<DigitSample> guard = blankReferenceSamples();
        guard.set(oldLabel, new DigitSample(pixels, oldLabel));
        var before = network.snapshot();

        var result = new FineTuneUseCase(network, guard).execute(pixels, 0);

        assertFalse(result.applied());
        assertTrue(result.message().contains("ухудшило"), result.message());
        var after = network.snapshot();
        assertArrayEquals(before.inputWeights(), after.inputWeights());
        assertArrayEquals(before.hiddenBiases(), after.hiddenBiases());
        assertArrayEquals(before.outputWeights(), after.outputWeights());
        assertArrayEquals(before.outputBiases(), after.outputBiases());
        assertEquals(oldLabel, network.predict(pixels).digit());
    }

    private List<DigitSample> blankReferenceSamples() {
        List<DigitSample> samples = new ArrayList<>();
        for (int digit = 0; digit < 10; digit++) {
            samples.add(new DigitSample(new double[DigitSample.PIXEL_COUNT], digit));
        }
        return samples;
    }

    private double[] initiallyMisclassifiedAsNonzero(DenseNeuralNetwork network) {
        for (int offset = 0; offset < DigitSample.PIXEL_COUNT; offset += 28) {
            double[] pixels = new double[DigitSample.PIXEL_COUNT];
            Arrays.fill(pixels, offset, offset + 28, 1.0);
            if (network.predict(pixels).digit() != 0) {
                return pixels;
            }
        }
        throw new AssertionError("Для проверки нужен пример, у которого исходный ответ отличается от 0");
    }
}
