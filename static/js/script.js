document.addEventListener('DOMContentLoaded', function() {

    // Variabel global untuk menyimpan objek grafik
    let chartInstance = null;
    const ctx = document.getElementById('myChart').getContext('2d');

    // --- Logika JavaScript ---
    const form = document.getElementById('predict-form');
    const loadingIndicator = document.getElementById('loading');
    
    // Element Hasil
    const elNextPred = document.getElementById('next-pred');
    const elLastPrice = document.getElementById('last-price');
    const elDelta = document.getElementById('delta');
    const elRmse = document.getElementById('rmse');
    const elMape = document.getElementById('mape');

    // Fungsi untuk mereset UI ke keadaan loading
    function setLoadingState() {
        loadingIndicator.style.display = 'block';
        elNextPred.innerText = "-";
        elLastPrice.innerText = "-";
        elDelta.innerText = "-";
        elDelta.className = "";
        elRmse.innerText = "-";
        elMape.innerText = "-";
        if (chartInstance) {
            chartInstance.destroy(); // Hapus grafik lama
        }
    }

    form.addEventListener('submit', async function(event) {
        event.preventDefault(); // Mencegah reload halaman
        
        setLoadingState(); // Masuk ke mode loading

        // Ambil data dari form
        const ticker = document.getElementById('ticker').value;
        const type = document.querySelector('input[name="type"]:checked').value;

        try {
            // Kirim data ke backend Flask (rute /predict)
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ ticker: ticker, type: type }),
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const results = await response.json(); // Ambil hasil JSON dari Flask
            
            loadingIndicator.style.display = 'none'; 

            // Tampilkan hasil ke HTML
            if (results.error) {
                alert(results.error);
            } else {
                elNextPred.innerText = results.next_pred;
                elLastPrice.innerText = results.last_price;
                elDelta.innerText = results.delta;
                
                // Atur warna delta
                if (results.delta.startsWith('+')) {
                    elDelta.className = 'positive';
                } else if (results.delta.startsWith('-')) {
                    elDelta.className = 'negative';
                }
                
                elRmse.innerText = results.rmse;
                elMape.innerText = results.mape;

                // Update Grafik
                updateChart(results.chart_data, ticker);
            }
        } catch (error) {
            loadingIndicator.style.display = 'none';
            alert('Terjadi kesalahan saat menghubungi server: ' + error.message);
            console.error("Fetch error:", error);
        }
    });

    function updateChart(chartData, ticker) {
        // Buat grafik baru dengan data dari Flask
        chartInstance = new Chart(ctx, {
            type: 'line', // Tipe grafik
            data: {
                labels: chartData.labels, // Sumbu X (Tanggal)
                datasets: [
                    {
                        label: `Harga Asli (${ticker})`,
                        data: chartData.harga_asli, // Sumbu Y (Harga)
                        borderColor: '#007bff',
                        borderWidth: 2,
                        pointRadius: 0,
                        spanGaps: true, 
                    },
                    {
                        label: 'Prediksi Test Set',
                        data: chartData.prediksi_uji, // Sumbu Y (Prediksi)
                        borderColor: '#dc3545',
                        borderWidth: 2,
                        borderDash: [5, 5], 
                        pointRadius: 0,
                        spanGaps: true,
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        ticks: { 
                            maxTicksLimit: 20, // Batasi jumlah label tanggal
                            autoSkip: true,
                         },
                         grid: { display: false }
                    },
                    y: {
                        ticks: {
                            callback: function(value) { return 'Rp ' + value.toLocaleString('id-ID'); }
                        }
                    }
                },
                interaction: {
                    mode: 'index',
                    intersect: false
                },
                plugins: {
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        callbacks: {
                            label: function(context) {
                                let label = context.dataset.label || '';
                                if (label) {
                                    label += ': ';
                                }
                                if (context.parsed.y !== null) {
                                    label += 'Rp ' + context.parsed.y.toLocaleString('id-ID');
                                }
                                return label;
                            }
                        }
                    },
                    legend: {
                        position: 'top',
                    }
                }
            }
        });
    }

});