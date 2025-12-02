#include "mainwindow.h"
#include <QLineEdit>
#include <QDoubleSpinBox>
#include <QPushButton>
#include <QProgressBar>
#include <QLabel>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QMessageBox>
#include <cmath>
#include <vector>
#include <array>
#include <iostream>

MainWindow::MainWindow(QWidget *parent)
    : QWidget(parent), m_lrTrained(false)
{
    setWindowTitle("Student Performance Tracker (Qt)");
    setMinimumSize(600, 360);

    // Inputs
    m_nameEdit = new QLineEdit();
    m_nameEdit->setPlaceholderText("Student name (optional)");

    m_midSpin = new QDoubleSpinBox();
    m_midSpin->setRange(0.0, 100.0);
    m_midSpin->setDecimals(1);
    m_midSpin->setSingleStep(0.5);
    m_midSpin->setSuffix("  mid");

    m_endSpin = new QDoubleSpinBox();
    m_endSpin->setRange(0.0, 100.0);
    m_endSpin->setDecimals(1);
    m_endSpin->setSingleStep(0.5);
    m_endSpin->setSuffix("  end");

    // Buttons
    m_calcBtn = new QPushButton("Calculate");
    m_clearBtn = new QPushButton("Clear");
    m_trainBtn = new QPushButton("Train on dummy data");

    connect(m_calcBtn, &QPushButton::clicked, this, &MainWindow::onCalculate);
    connect(m_clearBtn, &QPushButton::clicked, this, &MainWindow::onClear);
    connect(m_trainBtn, &QPushButton::clicked, this, &MainWindow::onTrainDummy);

    // Progress bars
    m_midBar = new QProgressBar();
    m_midBar->setRange(0, 100);
    m_midBar->setFormat("Mid: %v / 100");

    m_endBar = new QProgressBar();
    m_endBar->setRange(0, 100);
    m_endBar->setFormat("End: %v / 100");

    m_predBar = new QProgressBar();
    m_predBar->setRange(0, 100);
    m_predBar->setFormat("Predicted Next: %v / 100");

    // Result label
    m_resultLabel = new QLabel("Enter marks and press Calculate.");
    m_resultLabel->setWordWrap(true);

    // Layout
    auto *topLayout = new QGridLayout();
    topLayout->addWidget(new QLabel("Name:"), 0, 0);
    topLayout->addWidget(m_nameEdit, 0, 1, 1, 3);
    topLayout->addWidget(new QLabel("Mid-sem marks (0-100):"), 1, 0);
    topLayout->addWidget(m_midSpin, 1, 1);
    topLayout->addWidget(new QLabel("End-sem marks (0-100):"), 1, 2);
    topLayout->addWidget(m_endSpin, 1, 3);

    auto *btnLayout = new QHBoxLayout();
    btnLayout->addWidget(m_calcBtn);
    btnLayout->addWidget(m_clearBtn);
    btnLayout->addStretch();
    btnLayout->addWidget(m_trainBtn);

    auto *barsLayout = new QVBoxLayout();
    barsLayout->addWidget(m_midBar);
    barsLayout->addWidget(m_endBar);
    barsLayout->addWidget(m_predBar);

    auto *mainLayout = new QVBoxLayout(this);
    mainLayout->addLayout(topLayout);
    mainLayout->addLayout(btnLayout);
    mainLayout->addSpacing(10);
    mainLayout->addLayout(barsLayout);
    mainLayout->addSpacing(8);
    mainLayout->addWidget(m_resultLabel);

    // initialize LR weights to zeros
    m_lrWeights = {0.0, 0.0, 0.0};
}

void MainWindow::onCalculate()
{
    double mid = m_midSpin->value();
    double end = m_endSpin->value();

    // update progress bars
    m_midBar->setValue(int(std::round(mid)));
    m_endBar->setValue(int(std::round(end)));
    double predictedNext = predictNextSem(mid, end);
    m_predBar->setValue(int(std::round(predictedNext)));

    // simple weighted average method -> logistic mapping
    double weightedAvg = 0.4 * mid + 0.6 * end;
    double logisticPercentage = logisticProb(weightedAvg);

    // If LR trained, also compute LR probability
    double lrPercentage = -1.0;
    if (m_lrTrained) {
        lrPercentage = predictWithLR(mid, end);
        if (lrPercentage < 0) lrPercentage = 0;
        if (lrPercentage > 100) lrPercentage = 100;
    }

    // Final probability: show both (LR if available) otherwise logistic
    QString resultText;
    resultText += QString("Student: %1\n").arg(m_nameEdit->text().isEmpty() ? "<unnamed>" : m_nameEdit->text());
    resultText += QString("Weighted Avg: %1\n").arg(QString::number(weightedAvg, 'f', 2));
    resultText += QString("Predicted next-sem marks: %1\n\n").arg(QString::number(predictedNext, 'f', 1));

    resultText += QString("Placement probability (logistic model): %1%").arg(QString::number(logisticPercentage, 'f', 1));
    if (m_lrTrained) {
        resultText += QString("\nPlacement probability (linear regression trained on dummy data): %1%").arg(QString::number(lrPercentage, 'f', 1));
        // Combine them (simple average) to give a final number
        double combined = (logisticPercentage + lrPercentage) / 2.0;
        resultText += QString("\n\nCombined estimate: %1%").arg(QString::number(combined, 'f', 1));
        // verdict
        double p = combined;
        QString verdict = (p >= 75.0) ? "High chance" : (p >= 50.0) ? "Moderate chance" : (p >= 30.0) ? "Low chance" : "Unlikely";
        resultText += QString("\nVerdict: %1").arg(verdict);
    } else {
        double p = logisticPercentage;
        QString verdict = (p >= 75.0) ? "High chance" : (p >= 50.0) ? "Moderate chance" : (p >= 30.0) ? "Low chance" : "Unlikely";
        resultText += QString("\n\nVerdict: %1").arg(verdict);
    }

    m_resultLabel->setText(resultText);
}

void MainWindow::onClear()
{
    m_nameEdit->clear();
    m_midSpin->setValue(0.0);
    m_endSpin->setValue(0.0);
    m_midBar->setValue(0);
    m_endBar->setValue(0);
    m_predBar->setValue(0);
    m_resultLabel->setText("Enter marks and press Calculate.");
}

void MainWindow::onTrainDummy()
{
    // Create a small dummy dataset (mid, end) -> placement probability (%) as labels.
    // These are synthetic examples to demonstrate training; not real world.
    std::vector<std::array<double,2>> X = {
        {30, 32}, {40, 45}, {50, 55}, {60, 62}, {70, 75},
        {80, 82}, {45, 48}, {55, 58}, {35, 40}, {90, 92},
        {20, 25}, {65, 68}, {75, 70}, {85, 88}
    };
    // Labels: hypothetical placement probabilities (0..100)
    std::vector<double> y;
    y.reserve(X.size());
    for (auto &pt : X) {
        double mid = pt[0], end = pt[1];
        // create a target with end more important + some nonlinearity
        double avg = 0.4 * mid + 0.6 * end;
        double p = 1.0 / (1.0 + std::exp(-(avg - 50.0) / 8.0)) * 100.0; // logistic-ish
        // add small variation
        p += ((std::rand() % 11) - 5) * 0.5;
        if (p < 0) p = 0;
        if (p > 100) p = 100;
        y.push_back(p);
    }

    computeLinearRegression(X, y);
    m_lrTrained = true;
    QMessageBox::information(this, "Training Complete", "Dummy linear regression model trained.\nYou can now press Calculate to see LR predictions.");
}

double MainWindow::logisticProb(double avg)
{
    // logistic-style mapping centered near 50, steeperness tuned
    double x = (avg - 50.0) / 8.0;
    double p = 1.0 / (1.0 + std::exp(-x));
    return p * 100.0;
}

double MainWindow::predictNextSem(double mid, double end)
{
    double delta = end - mid;
    double nextv = end + 0.5 * delta;
    if (nextv < 0) nextv = 0;
    if (nextv > 100) nextv = 100;
    return nextv;
}

void MainWindow::computeLinearRegression(const std::vector<std::array<double,2>>& X,
                                         const std::vector<double>& y)
{
    // Fit a linear model: y = w0 + w1*mid + w2*end using normal equations.
    // We'll compute theta = (X^T X)^{-1} X^T y for 3x3 invertible matrix.
    const size_t n = X.size();
    if (n == 0 || y.size() != n) return;

    // Build 3x3 matrix A = X^T X and vector b = X^T y
    double A[3][3] = {{0}};
    double b[3] = {0};

    for (size_t i = 0; i < n; ++i) {
        double xi0 = 1.0;
        double xi1 = X[i][0]; // mid
        double xi2 = X[i][1]; // end
        double yi = y[i];
        double xi[3] = {xi0, xi1, xi2};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                A[r][c] += xi[r] * xi[c];
            }
            b[r] += xi[r] * yi;
        }
    }

    // Solve 3x3 linear system A * w = b using Cramer's rule or Gaussian elimination.
    // We'll use Gaussian elimination (simple).
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }

    // Gaussian elimination
    const double EPS = 1e-12;
    for (int col = 0; col < 3; ++col) {
        // find pivot
        int pivot = col;
        for (int r = col; r < 3; ++r)
            if (std::fabs(M[r][col]) > std::fabs(M[pivot][col])) pivot = r;
        if (std::fabs(M[pivot][col]) < EPS) {
            // singular (shouldn't happen with our dummy data); fallback to zeros
            m_lrWeights = {0.0, 0.0, 0.0};
            return;
        }
        // swap rows
        if (pivot != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[pivot][c]);
        }
        // normalize row
        double diag = M[col][col];
        for (int c = col; c < 4; ++c) M[col][c] /= diag;
        // eliminate below
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            double factor = M[r][col];
            for (int c = col; c < 4; ++c) M[r][c] -= factor * M[col][c];
        }
    }

    // solution in last column
    m_lrWeights[0] = M[0][3];
    m_lrWeights[1] = M[1][3];
    m_lrWeights[2] = M[2][3];

    // Optional: print weights to console for debugging
    std::cout << "LR weights: w0=" << m_lrWeights[0]
              << " w1=" << m_lrWeights[1]
              << " w2=" << m_lrWeights[2] << std::endl;
}

double MainWindow::predictWithLR(double mid, double end)
{
    // y = w0 + w1*mid + w2*end
    double y = m_lrWeights[0] + m_lrWeights[1] * mid + m_lrWeights[2] * end;
    // Clip to 0..100
    if (y < 0) y = 0;
    if (y > 100) y = 100;
    return y;
}
