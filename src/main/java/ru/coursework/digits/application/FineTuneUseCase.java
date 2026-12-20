package ru.coursework.digits.application;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.Prediction;
import ru.coursework.digits.domain.port.NeuralNetworkPort;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public final class FineTuneUseCase {
    private static final int CLASS_COUNT = 10;
    private static final int MAX_STEPS = 24;
    private static final int NEW_EXAMPLE_COPIES = 3;
    private static final double LEARNING_RATE = 0.003;
    private static final double MIN_LOSS_IMPROVEMENT = 1e-6;

    private final NeuralNetworkPort network;
    private final List<List<DigitSample>> replayByClass = new ArrayList<>();
    private final List<DigitSample> guard = new ArrayList<>();

    public FineTuneUseCase(NeuralNetworkPort network, List<DigitSample> referenceSamples) {
        this.network = network;

        for (int label = 0; label < CLASS_COUNT; label++) {
            int digit = label;
            List<DigitSample> samples = referenceSamples.stream().filter(sample -> sample.label() == digit).toList();

            if (samples.isEmpty()) {
                throw new IllegalArgumentException("Нужны опорные примеры всех десяти цифр");
            }

            int replayCount = samples.size() > 1 ? Math.max(1, samples.size() / 5) : 0;
            replayByClass.add(samples.subList(0, replayCount));
            guard.addAll(samples.subList(replayCount, samples.size()));
        }
    }

    public Result execute(double[] pixels, int correctLabel) {
        DigitSample sample = new DigitSample(pixels, correctLabel);

        if (Arrays.stream(sample.pixels()).sum() < 4.0) {
            throw new IllegalArgumentException("На изображении не обнаружена цифра");
        }

        synchronized (network) {
            return updateWeights(sample);
        }
    }

    private Result updateWeights(DigitSample sample) {
        double[] pixels = sample.pixels();
        double initialLoss = loss(network.predict(pixels), sample.label());
        int[] correctBefore = correctByClass();

        if (Thread.currentThread().isInterrupted()) {
            return new Result(false, initialLoss, "Дообучение отменено");
        }
        if (initialLoss <= MIN_LOSS_IMPROVEMENT) {
            return new Result(false, initialLoss, "Модель уже уверенно распознаёт этот пример");
        }

        var before = network.snapshot();
        boolean accepted = false;
        boolean guardRejected = false;
        try {
            // Start the local update with fresh momentum, as in full training.
            network.restore(before);
            for (int step = 0; step < MAX_STEPS && !Thread.currentThread().isInterrupted(); step++) {
                network.trainBatch(batch(sample, step), LEARNING_RATE);
                Prediction prediction = network.predict(pixels);
                double candidateLoss = loss(prediction, sample.label());
                if (prediction.digit() != sample.label() || !(candidateLoss < initialLoss - MIN_LOSS_IMPROVEMENT)) {
                    continue;
                }

                int[] correctAfter = correctByClass();
                if (Thread.currentThread().isInterrupted()) {
                    break;
                }
                if (!noClassRegressed(correctBefore, correctAfter)) {
                    guardRejected = true;
                    continue;
                }

                accepted = true;
                return new Result(true, candidateLoss, "Веса модели обновлены. Проверка по всем цифрам пройдена");
            }

            String message = Thread.currentThread().isInterrupted() ? "Дообучение отменено"
                    : guardRejected ? "Дообучение ухудшило результат на опорных примерах"
                    : "Модель не смогла надёжно усвоить новый пример";
            return new Result(false, initialLoss, message + ". Исходные веса восстановлены");
        } finally {
            if (!accepted) {
                network.restore(before);
            }
        }
    }

    private List<DigitSample> batch(DigitSample sample, int step) {
        List<DigitSample> batch = new ArrayList<>(NEW_EXAMPLE_COPIES + CLASS_COUNT);
        for (int copy = 0; copy < NEW_EXAMPLE_COPIES; copy++) {
            batch.add(sample);
        }
        for (List<DigitSample> replay : replayByClass) {
            if (!replay.isEmpty()) {
                batch.add(replay.get(step % replay.size()));
            }
        }
        return batch;
    }

    private int[] correctByClass() {
        int[] correct = new int[CLASS_COUNT];

        for (DigitSample sample : guard) {
            if (Thread.currentThread().isInterrupted()) {
                break;
            }
            if (network.predict(sample.pixels()).digit() == sample.label()) {
                correct[sample.label()]++;
            }
        }

        return correct;
    }

    private boolean noClassRegressed(int[] before, int[] after) {
        for (int digit = 0; digit < CLASS_COUNT; digit++) {
            if (after[digit] < before[digit]) {
                return false;
            }
        }
        return true;
    }

    private double loss(Prediction prediction, int label) {
        return -Math.log(Math.max(1e-12, prediction.probabilities()[label]));
    }

    public record Result(boolean applied, double loss, String message) {
    }
}
