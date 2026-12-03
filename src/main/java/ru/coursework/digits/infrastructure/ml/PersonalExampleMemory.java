package ru.coursework.digits.infrastructure.ml;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.Prediction;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.HashMap;

final class PersonalExampleMemory {
    private final List<DigitSample> examples = new ArrayList<>();
    private final Map<DigitSample, double[]> pixelsByExample = new HashMap<>();

    void add(DigitSample sample) {
        double[] pixels = sample.pixels();
        examples.removeIf(old -> Arrays.equals(old.pixels(), pixels));

        while (examples.stream().filter(old -> old.label() == sample.label()).count() >= 20) {
            examples.remove(examples.stream().filter(old -> old.label() == sample.label()).findFirst().orElseThrow());
        }

        examples.add(sample);
        pixelsByExample.put(sample, pixels);
        pixelsByExample.keySet().retainAll(examples);
    }

    List<DigitSample> snapshot() {
        return List.copyOf(examples);
    }

    void restore(List<DigitSample> samples) {
        examples.clear();
        pixelsByExample.clear();
        samples.forEach(this::add);
    }

    double[] adjust(double[] pixels, double[] probabilities) {
        if (examples.isEmpty()) {
            return probabilities;
        }

        double[] similarityByClass = new double[10];

        for (DigitSample example : examples) {
            similarityByClass[example.label()] = Math.max(similarityByClass[example.label()],
                    similarity(pixels, pixelsByExample.get(example)));
        }

        int label = 0;

        for (int digit = 1; digit < 10; digit++) {
            if (similarityByClass[digit] > similarityByClass[label]) {
                label = digit;
            }
        }

        double similarity = similarityByClass[label];
        Prediction base = Prediction.from(probabilities);
        double threshold = base.confidence() >= 0.90 && base.digit() != label ? 0.98 : 0.93;

        if (similarity < threshold) {
            return probabilities;
        }

        for (int digit = 0; digit < 10; digit++) {
            if (digit != label && similarityByClass[digit] > similarity - 0.02) {
                return probabilities;
            }
        }

        double influence = Math.min(0.98, 0.98 * (similarity - threshold) / (1.0 - threshold));
        double[] result = probabilities.clone();

        for (int digit = 0; digit < result.length; digit++) {
            result[digit] *= 1.0 - influence;
        }

        result[label] += influence;

        return result;
    }

    private double similarity(double[] first, double[] second) {
        double firstEnergy = 0.0;
        double secondEnergy = 0.0;

        for (int i = 0; i < first.length; i++) {
            firstEnergy += first[i] * first[i];
            secondEnergy += second[i] * second[i];
        }

        if (firstEnergy < 1e-9 || secondEnergy < 1e-9) {
            return 0.0;
        }

        double maximum = 0.0;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                double dot = 0.0;

                for (int y = 1; y < 27; y++) {
                    for (int x = 1; x < 27; x++) {
                        dot += first[y * 28 + x] * second[(y + dy) * 28 + x + dx];
                    }
                }

                maximum = Math.max(maximum, dot / Math.sqrt(firstEnergy * secondEnergy));
            }
        }

        return Math.min(1.0, maximum);
    }
}
