<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration
{
    /**
     * Run the migrations.
     */
    public function up(): void
    {
        Schema::table('ocr_results', function (Blueprint $table) {
            $table->string('original_name')->nullable()->after('image');
            $table->string('mime_type')->nullable()->after('original_name');
            $table->unsignedBigInteger('file_size')->nullable()->after('mime_type');
            $table->string('status')->default('processing')->after('text');
            $table->text('error_message')->nullable()->after('status');
            $table->json('ai_response')->nullable()->after('structured_data');
        });
    }

    /**
     * Reverse the migrations.
     */
    public function down(): void
    {
        Schema::table('ocr_results', function (Blueprint $table) {
            $table->dropColumn([
                'original_name',
                'mime_type',
                'file_size',
                'status',
                'error_message',
                'ai_response',
            ]);
        });
    }
};
