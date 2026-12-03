package ru.coursework.digits.presentation.component;

import javafx.geometry.Pos;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressBar;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.Priority;
import ru.coursework.digits.domain.model.Prediction;

import java.util.ArrayList;
import java.util.List;

public final class ProbabilityPane extends GridPane {
    private final List<ProgressBar> bars = new ArrayList<>();
    private final List<Label> values = new ArrayList<>();

    public ProbabilityPane() {
        setHgap(9);
        setVgap(6);
        setAlignment(Pos.CENTER);

        for (int digit = 0; digit < 10; digit++) {
            Label name = new Label(Integer.toString(digit));
            name.getStyleClass().add("probability-digit");

            ProgressBar bar = new ProgressBar(0);
            bar.setMaxWidth(Double.MAX_VALUE);
            GridPane.setHgrow(bar, Priority.ALWAYS);

            Label value = new Label("0,0 %");
            value.getStyleClass().add("probability-value");
            addRow(digit, name, bar, value);
            bars.add(bar);
            values.add(value);
        }
    }

    public void update(Prediction prediction) {
        double[] probabilities = prediction == null ? new double[10] : prediction.probabilities();

        for (int digit = 0; digit < 10; digit++) {
            bars.get(digit).setProgress(probabilities[digit]);
            values.get(digit).setText(String.format("%.1f %%", probabilities[digit] * 100));
        }
    }
}
