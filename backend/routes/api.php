<?php

use Illuminate\Support\Facades\Route;
use App\Http\Controllers\OcrController;

Route::post('/ocr/process', [OcrController::class, 'processImage']);