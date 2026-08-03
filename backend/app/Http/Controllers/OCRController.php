<?php

namespace App\Http\Controllers;

use App\Models\OCRResult;
use Illuminate\Http\Client\ConnectionException;
use Illuminate\Http\Client\RequestException;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Log;

class OcrController extends Controller
{
    public function processImage(Request $request)
    {
        $request->validate([
            'image' => 'required|image|mimes:jpeg,png,jpg|max:10240',
        ]);

        $image = $request->file('image');
        $storedPath = $image->store('ocr-images');
        $originalName = $this->sanitizeUtf8($image->getClientOriginalName());
        $mimeType = $this->sanitizeUtf8($image->getClientMimeType());

        $record = OCRResult::create([
            'image' => $storedPath,
            'original_name' => $originalName,
            'mime_type' => $mimeType,
            'file_size' => $image->getSize(),
            'status' => 'processing',
        ]);

        try {
            $aiServiceUrl = rtrim((string) config('services.ai.url', 'http://ai-service:5000'), '/');
            $aiServiceTimeout = min(max((int) config('services.ai.timeout', 30), 15), 60);
            $aiServiceHealthTimeout = (int) config('services.ai.health_timeout', 5);

            $readinessError = $this->checkAiServiceReadiness($aiServiceUrl, $aiServiceHealthTimeout);

            if ($readinessError !== null) {
                $this->markResultFailed($record, $readinessError);
                Log::warning('OCR readiness check failed: ' . $readinessError);

                return response()->json([
                    'error' => $readinessError,
                ], 503, [], JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE);
            }

            $response = Http::connectTimeout(5)
                ->timeout($aiServiceTimeout)
                ->retry(3, 1000)
                ->attach(
                    'file',
                    file_get_contents($image->getRealPath()),
                    $image->getClientOriginalName()
                )
                ->post("{$aiServiceUrl}/predict");

            $response->throw();

            $payload = $this->sanitizeUtf8($response->json() ?? []);
            $ocrText = trim((string) $this->sanitizeUtf8(data_get($payload, 'text', '')));

            $structured = $this->normalizeStructuredFields(
                $this->sanitizeUtf8(data_get($payload, 'structured', [])),
                $ocrText
            );

            if ($this->isEmptyStructuredFields($structured)) {
                $structured = $this->normalizeStructuredFields(
                    $this->extractFormFields($ocrText),
                    $ocrText
                );
            }

            $structuredData = $this->buildStructuredData($ocrText, $structured, $payload);

            $record->update([
                'status' => 'completed',
                'text' => $ocrText,
                'name_kanji' => $structured['name_kanji'],
                'kana' => $structured['kana'],
                'gender' => $structured['gender'],
                'birth_date' => $structured['birth_date'],
                'birth_date_iso' => $structured['birth_date_iso'],
                'postal_code' => $structured['postal_code'],
                'address' => $structured['address'],
                'phone_number' => $structured['phone_number'],
                'structured_data' => $structuredData,
                'ai_response' => $payload,
                'error_message' => null,
            ]);

            return response()->json([
                'success' => true,
                'data' => $payload,
                'structured' => $structured,
                'record' => $this->sanitizeUtf8($record->fresh()?->toArray() ?? []),
            ], 200, [], JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE);
        } catch (ConnectionException $e) {
            $errorMessage = $this->isTimeoutError($e->getMessage())
                ? 'OCR service timed out while processing the image.'
                : 'OCR service is unavailable.';

            $this->markResultFailed($record, $errorMessage, $e->getMessage());
            Log::error('OCR Error: ' . $e->getMessage());

            return response()->json([
                'error' => $errorMessage,
                'message' => $e->getMessage(),
            ], $this->isTimeoutError($e->getMessage()) ? 504 : 503, [], JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE);
        } catch (RequestException $e) {
            $errorMessage = $this->extractRequestErrorMessage($e);
            $this->markResultFailed($record, $errorMessage, $e->getMessage());
            Log::error('OCR Error: ' . $e->getMessage());

            return response()->json([
                'error' => $errorMessage,
                'message' => $e->getMessage(),
            ], $e->response?->status() ?? 500, [], JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE);
        } catch (\Throwable $e) {
            $this->markResultFailed($record, 'An error occurred during image processing.', $e->getMessage());
            Log::error('OCR Error: ' . $e->getMessage());

            return response()->json([
                'error' => 'An error occurred during image processing.',
            ], 500, [], JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE);
        }
    }

    private function checkAiServiceReadiness(string $aiServiceUrl, int $timeoutSeconds): ?string
    {
        try {
            $response = Http::connectTimeout(5)
                ->timeout(max(6, $timeoutSeconds))
                ->acceptJson()
                ->get("{$aiServiceUrl}/health");
        } catch (ConnectionException $e) {
            Log::warning('AI service health check connection failed: ' . $e->getMessage());
            return 'OCR service is unavailable.';
        }

        if ($response->successful()) {
            return null;
        }

        $detail = $this->sanitizeUtf8(
            data_get($response->json(), 'detail')
            ?? data_get($response->json(), 'message')
        );

        if (is_string($detail) && trim($detail) !== '') {
            return trim($detail);
        }

        if ($response->status() === 503) {
            return 'OCR model is still loading. Please try again shortly.';
        }

        return 'OCR service is unavailable.';
    }

    private function isTimeoutError(string $message): bool
    {
        $message = strtolower($message);

        return str_contains($message, 'curl error 28')
            || str_contains($message, 'operation timed out');
    }

    private function markResultFailed(OCRResult $record, string $message, ?string $details = null): void
    {
        $record->update([
            'status' => 'failed',
            'error_message' => $this->sanitizeUtf8($details ? "{$message} {$details}" : $message),
        ]);
    }

    private function extractRequestErrorMessage(RequestException $e): string
    {
        $detail = $this->sanitizeUtf8(
            data_get($e->response?->json(), 'detail')
            ?? data_get($e->response?->json(), 'message')
        );

        if (is_string($detail) && trim($detail) !== '') {
            return trim($detail);
        }

        return 'Failed to extract text from image.';
    }

    private function normalizeStructuredFields(mixed $structured, string $ocrText): array
    {
        $structured = is_array($structured) ? $structured : [];

        $normalized = [
            'name_kanji' => $this->cleanValue($structured['name_kanji'] ?? null),
            'kana' => $this->cleanKana($structured['kana'] ?? null),
            'gender' => $this->normalizeGender($structured['gender'] ?? null),
            'birth_date' => $this->cleanValue($structured['birth_date'] ?? null),
            'birth_date_iso' => $this->cleanValue($structured['birth_date_iso'] ?? null),
            'postal_code' => $this->normalizePostalCode($structured['postal_code'] ?? null),
            'address' => $this->normalizeAddress($structured['address'] ?? null),
            'phone_number' => $this->normalizePhoneNumber($structured['phone_number'] ?? null),
        ];

        if ($normalized['birth_date_iso'] === null && $normalized['birth_date'] !== null) {
            $normalized['birth_date_iso'] = $this->convertBirthDateToIso($normalized['birth_date']);
        }

        if ($normalized['name_kanji'] === null || $normalized['kana'] === null || $normalized['postal_code'] === null) {
            $fallback = $this->extractFormFields($ocrText);

            foreach ($normalized as $key => $value) {
                if ($value === null && isset($fallback[$key])) {
                    $normalized[$key] = $fallback[$key];
                }
            }
        }

        return $normalized;
    }

    private function isEmptyStructuredFields(array $structured): bool
    {
        foreach ($structured as $value) {
            if ($value !== null && $value !== '') {
                return false;
            }
        }

        return true;
    }

    private function extractFormFields(string $ocrText): array
    {
        $normalizedText = trim(preg_replace("/\r\n?/", "\n", $ocrText) ?? '');
        $lines = array_values(array_filter(array_map('trim', preg_split('/\n+/', $normalizedText) ?: [])));
        $joined = implode("\n", $lines);
        $compact = preg_replace('/\s+/u', '', $joined) ?? '';

        $nameKanji = $this->findNameKanji($lines, $joined);
        $kana = $this->findKana($lines, $joined);
        $gender = $this->findGender($joined);
        $birthDate = $this->findBirthDate($joined);
        $birthDateIso = $birthDate ? $this->convertBirthDateToIso($birthDate) : null;
        $postalCode = $this->findPostalCode($compact, $joined);
        $address = $this->findAddress($lines, $joined);
        $phoneNumber = $this->findPhoneNumber($compact, $joined);

        return [
            'name_kanji' => $nameKanji,
            'kana' => $kana,
            'gender' => $gender,
            'birth_date' => $birthDate,
            'birth_date_iso' => $birthDateIso,
            'postal_code' => $postalCode,
            'address' => $address,
            'phone_number' => $phoneNumber,
            'raw_text' => $normalizedText,
            'lines' => $lines,
        ];
    }

    private function buildStructuredData(string $ocrText, array $structured, array $aiResponse = []): array
    {
        $normalizedText = trim(preg_replace("/\r\n?/", "\n", $ocrText) ?? '');
        $lines = array_values(array_filter(array_map('trim', preg_split('/\n+/', $normalizedText) ?: [])));

        return [
            'raw_text' => $this->sanitizeUtf8($normalizedText),
            'lines' => $this->sanitizeUtf8($lines),
            'line_count' => count($lines),
            'ai_response' => $this->sanitizeUtf8($aiResponse),
            'extracted' => [
                'name_kanji' => $this->sanitizeUtf8($structured['name_kanji']),
                'kana' => $this->sanitizeUtf8($structured['kana']),
                'gender' => $this->sanitizeUtf8($structured['gender']),
                'birth_date' => $this->sanitizeUtf8($structured['birth_date']),
                'birth_date_iso' => $this->sanitizeUtf8($structured['birth_date_iso']),
                'postal_code' => $this->sanitizeUtf8($structured['postal_code']),
                'address' => $this->sanitizeUtf8($structured['address']),
                'phone_number' => $this->sanitizeUtf8($structured['phone_number']),
            ],
        ];
    }

    private function sanitizeUtf8(mixed $value): mixed
    {
        if (is_string($value)) {
            $sanitized = @iconv('UTF-8', 'UTF-8//IGNORE', $value);

            if ($sanitized !== false) {
                return $sanitized;
            }

            return mb_convert_encoding($value, 'UTF-8', 'UTF-8');
        }

        if ($value instanceof \Stringable) {
            return $this->sanitizeUtf8((string) $value);
        }

        if (is_array($value)) {
            return array_map(fn ($item) => $this->sanitizeUtf8($item), $value);
        }

        return $value;
    }

    private function findNameKanji(array $lines, string $joined): ?string
    {
        foreach ($lines as $index => $line) {
            if (preg_match('/(?:氏名|漢字|姓名)/u', $line)) {
                $inlineValue = $this->extractValueAfterLabel(
                    $line,
                    '/^(?:氏名|漢字|姓名|またはアルファベット)[:：]?\s*/u'
                );

                if ($inlineValue !== null) {
                    return $this->cleanNameKanji($inlineValue);
                }

                if (!empty($lines[$index + 1] ?? null)) {
                    return $this->cleanNameKanji($lines[$index + 1]);
                }
            }
        }

        if (preg_match('/[\p{Han}々〆ヶ]+(?:\s+[\p{Han}々〆ヶ]+)*/u', $joined, $matches)) {
            return $this->cleanNameKanji($matches[0]);
        }

        return null;
    }

    private function findKana(array $lines, string $joined): ?string
    {
        foreach ($lines as $index => $line) {
            if (preg_match('/(?:フリガナ|フリカナ|ふりがな|カナ)/u', $line)) {
                $inlineValue = $this->extractValueAfterLabel(
                    $line,
                    '/^(?:フリガナ|フリカナ|ふりがな|カナ)[:：]?\s*/u'
                );

                if ($inlineValue !== null) {
                    return $this->cleanKana($inlineValue);
                }

                if (!empty($lines[$index + 1] ?? null)) {
                    return $this->cleanKana($lines[$index + 1]);
                }
            }
        }

        if (preg_match('/[ァ-ヶー・]+(?:\s+[ァ-ヶー・]+)*/u', $joined, $matches)) {
            return $this->cleanKana($matches[0]);
        }

        return null;
    }

    private function findGender(string $joined): ?string
    {
        if (preg_match('/(?:性別[:：]?\s*)?(?:女性|女)/u', $joined)) {
            return 'female';
        }

        if (preg_match('/(?:性別[:：]?\s*)?(?:男性|男)/u', $joined)) {
            return 'male';
        }

        return null;
    }

    private function findBirthDate(string $joined): ?string
    {
        if (preg_match('/(明治|大正|昭和|平成|令和)\s*(\d{1,2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日/u', $joined, $matches)) {
            return sprintf('%s%d年%d月%d日', $matches[1], (int) $matches[2], (int) $matches[3], (int) $matches[4]);
        }

        if (preg_match('/(明治|大正|昭和|平成|令和)\s*(\d{1,2})\s*([\/\-.])\s*(\d{1,2})\s*([\/\-.])\s*(\d{1,2})/u', $joined, $matches)) {
            return sprintf('%s%d年%d月%d日', $matches[1], (int) $matches[2], (int) $matches[4], (int) $matches[6]);
        }

        if (preg_match('/(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日/u', $joined, $matches)) {
            return sprintf('%04d年%d月%d日', (int) $matches[1], (int) $matches[2], (int) $matches[3]);
        }

        if (preg_match('/(\d{4})\s*([\/\-.])\s*(\d{1,2})\s*([\/\-.])\s*(\d{1,2})/u', $joined, $matches)) {
            return sprintf('%04d年%d月%d日', (int) $matches[1], (int) $matches[3], (int) $matches[5]);
        }

        return null;
    }

    private function convertBirthDateToIso(?string $birthDate): ?string
    {
        if ($birthDate === null) {
            return null;
        }

        if (preg_match('/^(明治|大正|昭和|平成|令和)(\d{1,2})年(\d{1,2})月(\d{1,2})日$/u', $birthDate, $matches)) {
            $era = $matches[1];
            $year = (int) $matches[2];
            $month = (int) $matches[3];
            $day = (int) $matches[4];

            $eraBaseYears = [
                '明治' => 1867,
                '大正' => 1911,
                '昭和' => 1925,
                '平成' => 1988,
                '令和' => 2018,
            ];

            $isoYear = ($eraBaseYears[$era] ?? 0) + $year;

            if ($isoYear > 0) {
                return sprintf('%04d-%02d-%02d', $isoYear, $month, $day);
            }
        }

        if (preg_match('/^(\d{4})年(\d{1,2})月(\d{1,2})日$/u', $birthDate, $matches)) {
            return sprintf('%04d-%02d-%02d', (int) $matches[1], (int) $matches[2], (int) $matches[3]);
        }

        return null;
    }

    private function findPostalCode(string $compact, string $joined): ?string
    {
        if (preg_match('/〒?\s*(\d{3})[-ー－](\d{4})/u', $compact, $matches)) {
            return $matches[1] . '-' . $matches[2];
        }

        if (preg_match('/〒?\s*(\d{7})/u', $compact, $matches)) {
            return substr($matches[1], 0, 3) . '-' . substr($matches[1], 3, 4);
        }

        if (preg_match('/(\d{3})\s*(\d{4})/u', $compact, $matches)) {
            return $matches[1] . '-' . $matches[2];
        }

        return null;
    }

    private function findAddress(array $lines, string $joined): ?string
    {
        foreach ($lines as $index => $line) {
            if (preg_match('/(?:住所|所在地)/u', $line)) {
                $value = $this->extractValueAfterLabel($line, '/^(?:住所|所在地)[:：]?\s*/u') ?? '';
                $nextLine = trim($lines[$index + 1] ?? '');

                if ($value !== '') {
                    return $this->normalizeAddress($value);
                }

                if ($nextLine !== '' && !preg_match('/^(?:電話|TEL|〒|郵便番号|性別|生年月日|フリガナ|フリカナ|ふりがな)/u', $nextLine)) {
                    return $this->normalizeAddress($nextLine);
                }
            }
        }

        if (preg_match('/(?:東京都|北海道|(?:京都|大阪)府|.{2,3}県).*/u', $joined, $matches)) {
            return $this->normalizeAddress($matches[0]);
        }

        return null;
    }

    private function findPhoneNumber(string $compact, string $joined): ?string
    {
        if (preg_match('/0\d{1,4}[-ー－]\d{1,4}[-ー－]\d{3,4}/u', $compact, $matches)) {
            return str_replace(['ー', '－'], '-', $matches[0]);
        }

        if (preg_match('/0\d{9,10}/', $compact, $matches)) {
            return $matches[0];
        }

        if (preg_match('/(\d{2,4})[-ー－](\d{2,4})[-ー－](\d{3,4})/u', $joined, $matches)) {
            return $matches[1] . '-' . $matches[2] . '-' . $matches[3];
        }

        return null;
    }

    private function normalizeGender(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        if (preg_match('/female|女性|女/u', $value)) {
            return 'female';
        }

        if (preg_match('/male|男性|男/u', $value)) {
            return 'male';
        }

        return null;
    }

    private function normalizePostalCode(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        if (preg_match('/(\d{3})[-ー－]?(\d{4})/u', $value, $matches)) {
            return $matches[1] . '-' . $matches[2];
        }

        return $value;
    }

    private function normalizeAddress(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        $value = str_replace(["\r", "\n", "　"], [' ', ' ', ' '], $value);
        $value = preg_replace('/\s+/u', ' ', $value) ?? $value;

        return trim($value);
    }

    private function normalizePhoneNumber(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        $value = str_replace(['ー', '－'], '-', $value);

        if (preg_match('/0\d{1,4}-\d{1,4}-\d{3,4}/u', $value, $matches)) {
            return $matches[0];
        }

        if (preg_match('/0\d{9,10}/', preg_replace('/\D/', '', $value) ?? '', $matches)) {
            $digits = $matches[0];

            if (strlen($digits) === 10) {
                return substr($digits, 0, 2) . '-' . substr($digits, 2, 4) . '-' . substr($digits, 6, 4);
            }

            if (strlen($digits) === 11) {
                return substr($digits, 0, 3) . '-' . substr($digits, 3, 4) . '-' . substr($digits, 7, 4);
            }
        }

        return $value;
    }

    private function cleanNameKanji(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        $value = preg_replace('/[^\p{Han}々〆ヶ\s]/u', '', $value) ?? '';
        $value = preg_replace('/\s+/u', ' ', $value) ?? $value;

        return $this->cleanValue($value);
    }

    private function cleanKana(mixed $value): ?string
    {
        $value = $this->cleanValue($value);

        if ($value === null) {
            return null;
        }

        $value = str_replace(['　'], ' ', $value);
        $value = preg_replace('/[^\p{Hiragana}\p{Katakana}\sー・]/u', '', $value) ?? '';
        $value = preg_replace('/\s+/u', ' ', $value) ?? $value;

        return $this->cleanValue($value);
    }

    private function cleanValue(mixed $value): ?string
    {
        if ($value === null) {
            return null;
        }

        $value = trim((string) $this->sanitizeUtf8($value));

        return $value === '' ? null : $value;
    }

    private function extractValueAfterLabel(string $line, string $pattern): ?string
    {
        if (!preg_match($pattern, $line)) {
            return null;
        }

        $value = trim((string) preg_replace($pattern, '', $line) ?? '');

        return $this->cleanValue($value);
    }
}
