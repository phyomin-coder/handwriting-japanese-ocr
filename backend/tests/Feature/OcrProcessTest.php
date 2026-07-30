<?php

namespace Tests\Feature;

use App\Models\OCRResult;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Storage;
use Tests\TestCase;

class OcrProcessTest extends TestCase
{
    use RefreshDatabase;

    public function test_process_image_stores_completed_result(): void
    {
        Storage::fake('local');
        config()->set('services.ai.url', 'http://ai-service:5000');

        Http::fake([
            'http://ai-service:5000/health' => Http::response([
                'status' => 'ok',
                'model_loaded' => true,
            ], 200),
            'http://ai-service:5000/predict' => Http::response([
                'success' => true,
                'text' => 'sample OCR text',
            ], 200),
        ]);

        $response = $this->post('/api/ocr/process', [
            'image' => UploadedFile::fake()->image('sample.jpg'),
        ]);

        $response->assertOk()
            ->assertJsonPath('success', true)
            ->assertJsonPath('record.status', 'completed')
            ->assertJsonPath('record.text', 'sample OCR text');

        $record = OCRResult::query()->first();

        $this->assertNotNull($record);
        $this->assertSame('completed', $record->status);
        $this->assertSame('sample OCR text', $record->text);
        $this->assertSame('sample.jpg', $record->original_name);
        $this->assertNotEmpty($record->image);

        Storage::disk('local')->assertExists($record->image);
    }

    public function test_process_image_persists_failed_result_when_ai_service_returns_error(): void
    {
        Storage::fake('local');
        config()->set('services.ai.url', 'http://ai-service:5000');

        Http::fake([
            'http://ai-service:5000/health' => Http::response([
                'status' => 'ok',
                'model_loaded' => true,
            ], 200),
            'http://ai-service:5000/predict' => Http::response([
                'detail' => 'OCR model is not ready yet.',
            ], 503),
        ]);

        $response = $this->post('/api/ocr/process', [
            'image' => UploadedFile::fake()->image('sample.jpg'),
        ]);

        $response->assertStatus(503)
            ->assertJsonPath('error', 'OCR model is not ready yet.');

        $record = OCRResult::query()->first();

        $this->assertNotNull($record);
        $this->assertSame('failed', $record->status);
        $this->assertNotEmpty($record->error_message);
    }

    public function test_process_image_extracts_japanese_form_fields(): void
    {
        Storage::fake('local');
        config()->set('services.ai.url', 'http://ai-service:5000');

        Http::fake([
            'http://ai-service:5000/health' => Http::response([
                'status' => 'ok',
                'model_loaded' => true,
            ], 200),
            'http://ai-service:5000/predict' => Http::response([
                'success' => true,
                'text' => 'タナカ タロウ / 男性 / 1990年1月2日 / 123-4567 / 東京都新宿区西新宿1-1-1 / 03-1234-5678',
                'structured' => [
                    'name_kanji' => '田中 太郎',
                    'kana' => 'タナカ タロウ',
                    'gender' => 'male',
                    'birth_date' => '1990年1月2日',
                    'birth_date_iso' => '1990-01-02',
                    'postal_code' => '123-4567',
                    'address' => '東京都新宿区西新宿1-1-1',
                    'phone_number' => '03-1234-5678',
                ],
            ], 200),
        ]);

        $response = $this->post('/api/ocr/process', [
            'image' => UploadedFile::fake()->image('japanese-form.jpg'),
        ]);

        $response->assertOk()
            ->assertJsonPath('record.name_kanji', '田中 太郎')
            ->assertJsonPath('record.kana', 'タナカ タロウ')
            ->assertJsonPath('record.gender', 'male')
            ->assertJsonPath('record.birth_date', '1990年1月2日')
            ->assertJsonPath('record.birth_date_iso', '1990-01-02')
            ->assertJsonPath('record.postal_code', '123-4567')
            ->assertJsonPath('record.address', '東京都新宿区西新宿1-1-1')
            ->assertJsonPath('record.phone_number', '03-1234-5678');

        $record = OCRResult::query()->first();

        $this->assertNotNull($record);
        $this->assertSame('田中 太郎', $record->name_kanji);
        $this->assertSame('タナカ タロウ', $record->kana);
        $this->assertSame('male', $record->gender);
        $this->assertSame('1990年1月2日', $record->birth_date);
        $this->assertSame('1990-01-02', $record->birth_date_iso);
        $this->assertSame('123-4567', $record->postal_code);
        $this->assertSame('東京都新宿区西新宿1-1-1', $record->address);
        $this->assertSame('03-1234-5678', $record->phone_number);
    }

    public function test_process_image_stores_full_structured_japanese_form_data(): void
    {
        Storage::fake('local');
        config()->set('services.ai.url', 'http://ai-service:5000');

        Http::fake([
            'http://ai-service:5000/health' => Http::response([
                'status' => 'ok',
                'model_loaded' => true,
            ], 200),
            'http://ai-service:5000/predict' => Http::response([
                'success' => true,
                'text' => '花田 正博 / ハナダ マサヒロ / 平成7年9月7日',
                'structured' => [
                    'name_kanji' => '花田 正博',
                    'kana' => 'ハナダ マサヒロ',
                    'gender' => 'male',
                    'birth_date' => '平成7年9月7日',
                    'birth_date_iso' => '1995-09-07',
                    'postal_code' => '102-0094',
                    'address' => '東京都千代田区紀尾井町3-6 紀尾井町パークビル',
                    'phone_number' => '03-3541-1684',
                ],
            ], 200),
        ]);

        $response = $this->post('/api/ocr/process', [
            'image' => UploadedFile::fake()->image('sample.jpg'),
        ]);

        $response->assertOk()
            ->assertJsonPath('record.name_kanji', '花田 正博')
            ->assertJsonPath('record.kana', 'ハナダ マサヒロ')
            ->assertJsonPath('record.gender', 'male')
            ->assertJsonPath('record.birth_date', '平成7年9月7日')
            ->assertJsonPath('record.birth_date_iso', '1995-09-07')
            ->assertJsonPath('record.postal_code', '102-0094')
            ->assertJsonPath('record.address', '東京都千代田区紀尾井町3-6 紀尾井町パークビル')
            ->assertJsonPath('record.phone_number', '03-3541-1684');

        $record = OCRResult::query()->first();

        $this->assertNotNull($record);
        $this->assertSame('花田 正博', $record->name_kanji);
        $this->assertSame('ハナダ マサヒロ', $record->kana);
        $this->assertSame('male', $record->gender);
        $this->assertSame('平成7年9月7日', $record->birth_date);
        $this->assertSame('1995-09-07', $record->birth_date_iso);
        $this->assertSame('102-0094', $record->postal_code);
        $this->assertSame('東京都千代田区紀尾井町3-6 紀尾井町パークビル', $record->address);
        $this->assertSame('03-3541-1684', $record->phone_number);
    }

    public function test_process_image_returns_readiness_error_when_ai_model_is_still_loading(): void
    {
        Storage::fake('local');
        config()->set('services.ai.url', 'http://ai-service:5000');

        Http::fake([
            'http://ai-service:5000/health' => Http::response([
                'detail' => 'OCR engine is loading.',
            ], 503),
        ]);

        $response = $this->post('/api/ocr/process', [
            'image' => UploadedFile::fake()->image('sample.jpg'),
        ]);

        $response->assertStatus(503)
            ->assertJsonPath('error', 'OCR engine is loading.');

        $record = OCRResult::query()->first();

        $this->assertNotNull($record);
        $this->assertSame('failed', $record->status);
        $this->assertStringContainsString('OCR engine is loading.', (string) $record->error_message);

        Http::assertSentCount(1);
        Http::assertSent(function ($request) {
            return str_ends_with($request->url(), '/health');
        });
    }
}
