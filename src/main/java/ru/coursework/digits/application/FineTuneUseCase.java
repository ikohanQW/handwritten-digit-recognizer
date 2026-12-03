package ru.coursework.digits.application;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.port.NeuralNetworkPort;

import java.util.Arrays;
import java.util.List;

public final class FineTuneUseCase {
    private final NeuralNetworkPort network;
    private final List<DigitSample> guard;

    public FineTuneUseCase(NeuralNetworkPort network, List<DigitSample> referenceSamples) {
        this.network = network;
        this.guard = List.copyOf(referenceSamples);

        for (int label = 0; label < 10; label++) {
            int digit = label;

            if (guard.stream().noneMatch(sample -> sample.label() == digit)) {
                throw new IllegalArgumentException("Нужны опорные примеры всех десяти цифр");
            }
        }
    }

    public synchronized Result execute(double[] pixels, int correctLabel) {
        DigitSample sample = new DigitSample(pixels, correctLabel);

        if (Arrays.stream(pixels).sum() < 4.0) {
            throw new IllegalArgumentException("На изображении не обнаружена цифра");
        }

        var before = network.snapshot();
        double initialLoss = loss(sample);
        int[] correctBefore = correctByClass();

        try {
            if (Thread.currentThread().isInterrupted()) {
                return new Result(false, initialLoss, "Дообучение отменено");
            }

            network.learnExample(sample);

            if (network.predict(pixels).digit() != correctLabel) {
                network.restore(before);

                return new Result(false, initialLoss,
                        "Пример слишком похож на сохранённую цифру другого класса; изменение отменено");
            }

            int[] correctAfter = correctByClass();

            if (Thread.currentThread().isInterrupted()) {
                network.restore(before);

                return new Result(false, initialLoss, "Дообучение отменено; модель восстановлена");
            }

            for (int digit = 0; digit < 10; digit++) {
                if (correctAfter[digit] < correctBefore[digit]) {
                    network.restore(before);

                    return new Result(false, initialLoss,
                            "Исправление отменено: оно ухудшает проверку других рисунков");
                }
            }

            return new Result(true, loss(sample), "Пример почерка сохранён; остальные цифры проверены");
        } catch (RuntimeException exception) {
            network.restore(before);
            throw exception;
        }
    }

    private int[] correctByClass() {
        int[] correct = new int[10];

        for (DigitSample sample : guard) {
            if (network.predict(sample.pixels()).digit() == sample.label()) {
                correct[sample.label()]++;
            }
        }

        return correct;
    }

    private double loss(DigitSample sample) {
        return -Math.log(Math.max(1e-12, network.predict(sample.pixels()).probabilities()[sample.label()]));
    }

    public record Result(boolean applied, double loss, String message) {
    }
}
